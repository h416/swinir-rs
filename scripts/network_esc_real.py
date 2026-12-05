"""ESC-Real (x4) ported for TorchScript tracing on MPS.

Adapted from https://github.com/dslisleedh/ESC (esc/archs/esc_real_arch.py),
Copyright (c) 2025 Dongheon Lee. MIT License (see licenses/ESC-LICENSE).

Paper: "Emulating Self-attention with Convolution for Efficient Image
Super-Resolution", ICCV 2025.

Changes from the original, all inference-only and weight-compatible with
ESC_Real_X4_{GAN,MSE}.pth (the Flex-attention checkpoints):
  - einops/basicsr dependencies removed (plain reshape/permute).
  - Attention computes the exact relative position bias. By default q/k/v
    are zero-padded from head_dim 16 to 64 so that MPS
    scaled_dot_product_attention takes its fast path (see ATTN_MODES);
    the original Flex/FlashBias paths are CUDA-only.
  - The relative position index is computed from arange on the fly instead
    of being stored, keeping the TorchScript file small.
  - ConvolutionalAttention uses split/cat instead of in-place slice writes.
  - The geometric ensemble of the large-kernel filter is folded at load time.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """Channels-first LayerNorm (original: LayerNorm(data_format='channels_first'))."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (self.dim,), self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class ConvolutionalAttention(nn.Module):
    def __init__(self, pdim: int):
        super().__init__()
        self.pdim = pdim
        self.sk_size = 3
        self.dwc_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(pdim, pdim // 2, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(pdim // 2, pdim * self.sk_size * self.sk_size, 1, 1, 0),
        )

    def forward(self, x: torch.Tensor, lk_filter: torch.Tensor) -> torch.Tensor:
        # Batch size 1 only (dynamic kernel is per-sample), as in the original
        # eval path.
        x1, x2 = torch.split(x, [self.pdim, x.shape[1] - self.pdim], dim=1)
        dynamic_kernel = self.dwc_proj(x1).reshape(self.pdim, 1, self.sk_size, self.sk_size)
        x1 = F.conv2d(x1, lk_filter, stride=1, padding=lk_filter.shape[-1] // 2) + F.conv2d(
            x1, dynamic_kernel, stride=1, padding=self.sk_size // 2, groups=self.pdim
        )
        return torch.cat([x1, x2], dim=1)


class ConvAttnWrapper(nn.Module):
    def __init__(self, dim: int, pdim: int):
        super().__init__()
        self.plk = ConvolutionalAttention(pdim)
        self.aggr = nn.Conv2d(dim, dim, 1, 1, 0)

    def forward(self, x: torch.Tensor, lk_filter: torch.Tensor) -> torch.Tensor:
        return self.aggr(self.plk(x, lk_filter))


class ConvFFN(nn.Module):
    def __init__(self, dim: int, kernel_size: int, exp_ratio: int):
        super().__init__()
        hidden = int(dim * exp_ratio)
        self.proj = nn.Conv2d(dim, hidden, 1, 1, 0)
        self.dwc = nn.Conv2d(hidden, hidden, kernel_size, 1, kernel_size // 2, groups=hidden)
        self.aggr = nn.Conv2d(hidden, dim, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.proj(x))
        x = F.gelu(self.dwc(x)) + x
        return self.aggr(x)


def relative_position_index(window_size: int, device: torch.device) -> torch.Tensor:
    """(N, N) index into the (2w-1)^2 bias table, N = window_size^2."""
    pos = torch.arange(window_size * window_size, device=device)
    ph = pos // window_size
    pw = pos % window_size
    rel_h = ph.view(1, -1) - ph.view(-1, 1) + window_size - 1  # [q, k] = k_h - q_h + w - 1
    rel_w = pw.view(1, -1) - pw.view(-1, 1) + window_size - 1
    return rel_h * (2 * window_size - 1) + rel_w


# Attention implementations:
#   "sdpa64"    exact; q/k/v zero-padded to head_dim 64 so that MPS SDPA takes its
#               fast path (other head dims fall back to a much slower kernel).
#   "baddbmm"   exact; per-head baddbmm + softmax + bmm.
#   "flashbias" ESC FlashBias checkpoints (ESC_Real_FB_R48_*): the bias is learned
#               as rank-R factors concatenated to q/k; SDPA without mask, head_dim 64.
ATTN_MODES = ("sdpa64", "baddbmm", "flashbias")
SDPA_HEAD_DIM = 64


class WindowAttention(nn.Module):
    def __init__(self, dim: int, window_size: int, num_heads: int,
                 attn_mode: str = "sdpa64", flashbias_rank: int = 48):
        super().__init__()
        assert attn_mode in ATTN_MODES, attn_mode
        self.attn_mode = attn_mode
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1, 1, 0)
        self.to_out = nn.Conv2d(dim, dim, 1, 1, 0)
        n = window_size * window_size
        if attn_mode == "flashbias":
            self.flashbias_q = nn.Parameter(torch.zeros(num_heads, n, flashbias_rank))
            self.flashbias_k = nn.Parameter(torch.zeros(num_heads, n, flashbias_rank))
        else:
            self.relative_position_bias = nn.Parameter(
                torch.zeros(num_heads, (2 * window_size - 1) ** 2)
            )

    def forward(self, x: torch.Tensor, rpe_index: torch.Tensor) -> torch.Tensor:
        ws = self.window_size
        heads = self.num_heads
        b, c, h, w = x.shape
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        hp, wp = x.shape[2], x.shape[3]
        h_div, w_div = hp // ws, wp // ws
        head_dim = c // heads

        qkv = self.to_qkv(x)
        n = ws * ws
        scale = head_dim ** -0.5

        if self.attn_mode == "baddbmm":
            bias = self.relative_position_bias[:, rpe_index.reshape(-1)].reshape(heads, n, n)
            # Heads-first layout: 'b (qkv heads c) (h wh) (w ww) -> qkv heads (b h w) (wh ww) c'
            qkv = qkv.reshape(b, 3, heads, head_dim, h_div, ws, w_div, ws)
            qkv = qkv.permute(1, 2, 0, 4, 6, 5, 7, 3)
            qkv = qkv.reshape(3, heads, b * h_div * w_div, n, head_dim)
            q = qkv[0] * scale
            k, v = qkv[1], qkv[2]
            bias = bias.type_as(q)
            # Per-head baddbmm fuses the bias add into QK^T (a broadcast add is
            # slow on MPS).
            outs = []
            for i in range(heads):
                score = torch.baddbmm(bias[i], q[i], k[i].transpose(1, 2))
                outs.append(torch.bmm(F.softmax(score, dim=-1), v[i]))
            out = torch.stack(outs, dim=0)  # heads (b h w) (wh ww) c
            # 'heads (b h w) (wh ww) c -> b (heads c) (h wh) (w ww)'
            out = out.reshape(heads, b, h_div, w_div, ws, ws, head_dim)
            out = out.permute(1, 0, 6, 2, 4, 3, 5)
        else:
            # 'b (qkv heads c) (h wh) (w ww) -> qkv (b h w) heads (wh ww) c'
            qkv = qkv.reshape(b, 3, heads, head_dim, h_div, ws, w_div, ws)
            qkv = qkv.permute(1, 0, 4, 6, 2, 5, 7, 3)
            qkv = qkv.reshape(3, b * h_div * w_div, heads, n, head_dim)
            q, k, v = qkv[0], qkv[1], qkv[2]
            if self.attn_mode == "sdpa64":
                bias = self.relative_position_bias[:, rpe_index.reshape(-1)].reshape(1, heads, n, n)
                pad = SDPA_HEAD_DIM - head_dim
                # Zero padding leaves q.k and the output unchanged.
                out = F.scaled_dot_product_attention(
                    F.pad(q, (0, pad)), F.pad(k, (0, pad)), F.pad(v, (0, pad)),
                    attn_mask=bias.type_as(q), scale=scale,
                )[..., :head_dim]
            else:  # flashbias: [q*s, Uq] . [k, Uk]^T = s*q.k + Uq.Uk^T
                bwin = q.shape[0]
                fq = self.flashbias_q.type_as(q).unsqueeze(0).expand(bwin, -1, -1, -1)
                fk = self.flashbias_k.type_as(q).unsqueeze(0).expand(bwin, -1, -1, -1)
                q_cat = torch.cat([q * scale, fq], dim=-1)
                k_cat = torch.cat([k, fk], dim=-1)
                v_cat = F.pad(v, (0, q_cat.shape[-1] - head_dim))
                out = F.scaled_dot_product_attention(q_cat, k_cat, v_cat, scale=1.0)[..., :head_dim]
            # '(b h w) heads (wh ww) c -> b (heads c) (h wh) (w ww)'
            out = out.reshape(b, h_div, w_div, heads, ws, ws, head_dim)
            out = out.permute(0, 3, 6, 1, 4, 2, 5)
        out = out.reshape(b, heads * head_dim, hp, wp)
        return self.to_out(out[:, :, :h, :w])


class Block(nn.Module):
    def __init__(self, dim: int, pdim: int, conv_blocks: int, window_size: int,
                 num_heads: int, exp_ratio: int, attn_mode: str = "sdpa64",
                 flashbias_rank: int = 48):
        super().__init__()
        self.ln_proj = LayerNorm2d(dim)
        self.proj = ConvFFN(dim, 3, 2)
        self.ln_attn = LayerNorm2d(dim)
        self.attn = WindowAttention(dim, window_size, num_heads, attn_mode, flashbias_rank)
        self.lns = nn.ModuleList([LayerNorm2d(dim) for _ in range(conv_blocks)])
        self.pconvs = nn.ModuleList([ConvAttnWrapper(dim, pdim) for _ in range(conv_blocks)])
        self.convffns = nn.ModuleList([ConvFFN(dim, 3, exp_ratio) for _ in range(conv_blocks)])
        self.ln_out = LayerNorm2d(dim)
        self.conv_out = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x: torch.Tensor, plk_filter: torch.Tensor,
                rpe_index: torch.Tensor) -> torch.Tensor:
        skip = x
        x = self.proj(self.ln_proj(x))
        x = x + self.attn(self.ln_attn(x), rpe_index)
        for ln, pconv, convffn in zip(self.lns, self.pconvs, self.convffns):
            x = x + pconv(convffn(ln(x)), plk_filter)
        x = self.conv_out(self.ln_out(x))
        return x + skip


def geo_ensemble(k: torch.Tensor) -> torch.Tensor:
    k_rot90 = torch.rot90(k, -1, [2, 3])
    return (k + k.flip([3]) + k.flip([2]) + k.flip([2, 3])
            + k_rot90 + k_rot90.flip([3]) + k_rot90.flip([2]) + k_rot90.flip([2, 3])) / 8


class ESCReal(nn.Module):
    def __init__(self, dim: int = 64, pdim: int = 16, kernel_size: int = 13,
                 n_blocks: int = 10, conv_blocks: int = 5, window_size: int = 32,
                 num_heads: int = 4, upscaling_factor: int = 4, exp_ratio: int = 2,
                 attn_mode: str = "sdpa64", flashbias_rank: int = 48):
        super().__init__()
        assert upscaling_factor == 4, "ESC-Real checkpoints are x4 only"
        self.window_size = window_size
        self.plk_filter = nn.Parameter(torch.zeros(pdim, pdim, kernel_size, kernel_size))
        self.proj = nn.Conv2d(3, dim, 3, 1, 1)
        self.blocks = nn.ModuleList([
            Block(dim, pdim, conv_blocks, window_size, num_heads, exp_ratio, attn_mode,
                  flashbias_rank)
            for _ in range(n_blocks)
        ])
        self.last = nn.Conv2d(dim, dim, 3, 1, 1)
        self.to_img = nn.Sequential(
            nn.UpsamplingNearest2d(scale_factor=2),
            nn.Conv2d(dim, dim, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.UpsamplingNearest2d(scale_factor=2),
            nn.Conv2d(dim, dim, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(dim, dim, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(dim, 3, 3, 1, 1),
        )
        self.skip = nn.Sequential(
            nn.Conv2d(3, dim * 2, 1, 1, 0),
            nn.Conv2d(dim * 2, dim * 2, 7, 1, 3, groups=dim * 2, padding_mode="reflect"),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(dim * 2, dim, 1, 1, 0),
        )

    def load_checkpoint(self, state: dict) -> None:
        """Load an official ESC-Real state dict and fold the filter ensemble."""
        state = dict(state)
        state["plk_filter"] = geo_ensemble(state["plk_filter"].float())
        self.load_state_dict(state, strict=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rpe_index = relative_position_index(self.window_size, x.device)
        feat = self.proj(x)
        skip = feat
        plk_filter = self.plk_filter
        for block in self.blocks:
            feat = block(feat, plk_filter, rpe_index)
        feat = self.last(feat) + skip + self.skip(x)
        return self.to_img(feat)

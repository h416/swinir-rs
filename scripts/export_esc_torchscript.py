#!/usr/bin/env python3
"""Export ESC-Real (x4) to TorchScript for swinir-rs.

Usage:
  python scripts/export_esc_torchscript.py [--weights weights/ESC_Real_X4_GAN.pth]
Output: weights/esc_real_x4_traced.pt

Weights (MIT): https://github.com/dslisleedh/ESC/releases/tag/1.0.0
  ESC_Real_X4_GAN.pth (perceptual) or ESC_Real_X4_MSE.pth (fidelity).
  FlashBias checkpoints (ESC_Real_FB_R48_*.pth) are detected automatically;
  they are separately fine-tuned models, not faster than the default here.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from network_esc_real import ESCReal

PROJECT_ROOT = Path(__file__).parent.parent
SCALE = 4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path,
                        default=PROJECT_ROOT / "weights" / "ESC_Real_X4_GAN.pth")
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "weights" / "esc_real_x4_traced.pt")
    args = parser.parse_args()

    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    state = state.get("params_ema", state.get("params", state))
    attn_mode = "flashbias" if "blocks.0.attn.flashbias_q" in state else "sdpa64"
    rank = state["blocks.0.attn.flashbias_q"].shape[-1] if attn_mode == "flashbias" else 48
    print(f"Attention: {attn_mode}")
    model = ESCReal(attn_mode=attn_mode, flashbias_rank=rank)
    model.load_checkpoint(state)
    model.eval().float()

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Device: {device}")
    model = model.to(device)

    dummy = torch.rand(1, 3, 256, 256, device=device)
    with torch.no_grad():
        traced = torch.jit.trace(model, dummy, check_trace=False)

    # Sizes that are and are not multiples of the 32px attention window.
    for h, w in [(256, 256), (128, 128), (360, 360), (200, 136)]:
        x = torch.rand(1, 3, h, w, device=device)
        with torch.no_grad():
            expected = model(x)
            actual = traced(x)
        assert actual.shape == (1, 3, h * SCALE, w * SCALE), actual.shape
        diff = (expected - actual).abs().max().item()
        print(f"  FP32 {h}x{w}: max diff = {diff:.2e}")
        assert diff < 1e-4, f"Output difference too large: {diff}"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(args.output))

    # Runtime precision conversion, as used by --bf16 / --fp16.
    for dtype, label in ((torch.bfloat16, "BF16"), (torch.float16, "FP16")):
        loaded = torch.jit.load(str(args.output), map_location=device).to(dtype=dtype).eval()
        for size in (128, 256):
            x = torch.rand(1, 3, size, size, device=device)
            with torch.no_grad():
                reference = model(x)
                actual = loaded(x.to(dtype))
            assert actual.dtype == dtype and torch.isfinite(actual).all().item()
            diff = (reference - actual.float()).abs().max().item()
            print(f"  {label} {size}x{size}: max diff vs FP32 = {diff:.2e}")
            assert diff < 0.1, f"{label} output differs too much: {diff}"

    print(f"Saved: {args.output} ({args.output.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()

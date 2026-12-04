#!/usr/bin/env python3
"""Export SwinIR models to TorchScript format.

Usage: python scripts/export_torchscript.py
Output: weights/swinir_real_x{2,4}_traced.pt

Prerequisites:
  - pip install torch==2.15.0 torchvision==0.29.2 timm
  - Download pretrained weights to weights/ directory (see README.md)
"""

import argparse
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from network_swinir import SwinIR

PROJECT_ROOT = Path(__file__).parent.parent

SWINIR_WEIGHTS = {
    2: PROJECT_ROOT / "weights" / "swinir_real_x2_gan.pth",
    4: PROJECT_ROOT / "weights" / "swinir_real_x4_gan.pth",
}

SWINIR_MODEL_PARAMS = dict(
    in_chans=3,
    img_size=64,
    window_size=8,
    img_range=1.0,
    depths=[6, 6, 6, 6, 6, 6],
    embed_dim=180,
    num_heads=[6, 6, 6, 6, 6, 6],
    mlp_ratio=2,
    upsampler="nearest+conv",
    resi_connection="1conv",
)

OUTPUT_DIR = PROJECT_ROOT / "weights"


def export(scale: int, from_torchscript: bool = False) -> None:
    weight_path = SWINIR_WEIGHTS[scale]
    output_path = OUTPUT_DIR / f"swinir_real_x{scale}_traced.pt"
    if not from_torchscript and not weight_path.exists():
        print(f"Weight file not found: {weight_path}", file=sys.stderr)
        sys.exit(1)

    print(f"=== Exporting x{scale} ===")
    model = SwinIR(upscale=scale, **SWINIR_MODEL_PARAMS)
    previous = None
    if from_torchscript:
        previous = torch.jit.load(str(output_path), map_location="cpu")
        state = previous.state_dict()
        print(f"  Reusing weights from: {output_path}")
    else:
        state = torch.load(weight_path, map_location="cpu", weights_only=True)
    if "params_ema" in state:
        state = state["params_ema"]
    elif "params" in state:
        state = state["params"]
    incompatible = model.load_state_dict(state, strict=False)
    # Official checkpoints do not contain our added scale/img_range buffers.
    allowed_missing = {"img_range"} | {
        key for key in model.state_dict() if key.endswith(".attn.scale")
    }
    missing = set(incompatible.missing_keys) - allowed_missing
    if missing or incompatible.unexpected_keys:
        raise RuntimeError(f"Incompatible weights: {incompatible}")
    model.eval()
    model = model.float()

    # Trace on MPS to embed device info in the graph
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"  Device: {device}")
    model = model.to(device)

    # Trace with 256x256 dummy input (triggers dynamic mask calculation path)
    dummy = torch.randn(1, 3, 256, 256, device=device)
    with torch.no_grad():
        traced = torch.jit.trace(model, dummy, check_trace=False)

    # Verify: compare PyTorch vs traced output
    test_input = torch.randn(1, 3, 128, 128, device=device)
    with torch.no_grad():
        out_orig = model(test_input)
        out_traced = traced(test_input)
    diff = (out_orig - out_traced).abs().max().item()
    print(f"  Verification: max diff = {diff:.2e}")
    assert diff < 1e-4, f"Output difference too large: {diff}"

    if previous is not None:
        previous = previous.to(device).eval()
        with torch.no_grad():
            old_output = previous(test_input)
        old_diff = (old_output - out_traced).abs().max().item()
        print(f"  Previous FP32 model: max diff = {old_diff:.2e}")
        assert old_diff < 1e-4, f"FP32 output changed: {old_diff}"
        del previous

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".pending.pt")
    traced.save(str(temporary_path))

    # Test the serialized FP32 model after runtime BF16 conversion, as used
    # by --bf16, at both a different size and the default tile size.
    try:
        bf16_model = torch.jit.load(str(temporary_path), map_location=device)
        bf16_model = bf16_model.to(dtype=torch.bfloat16).eval()
        bf16_reference = model.to(dtype=torch.bfloat16)
        for size in (128, 256):
            bf16_input = torch.randn(1, 3, size, size, device=device,
                                     dtype=torch.bfloat16)
            with torch.no_grad():
                actual = bf16_model(bf16_input)
                expected = bf16_reference(bf16_input)
            assert actual.shape == (1, 3, size * scale, size * scale)
            assert actual.dtype == torch.bfloat16
            assert torch.isfinite(actual).all().item()
            torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
            print(f"  BF16 verification: {size}x{size} OK")

        if output_path.exists():
            backup_path = output_path.with_suffix(".backup.pt")
            if backup_path.exists():
                raise FileExistsError(f"Preserve existing backup: {backup_path}")
            shutil.copy2(output_path, backup_path)
            print(f"  Backup: {backup_path}")
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"  Saved: {output_path}")
    print(f"  Size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-torchscript", action="store_true",
                        help="Reuse weights from the existing .pt models instead of .pth files")
    args = parser.parse_args()
    for scale in [2, 4]:
        export(scale, from_torchscript=args.from_torchscript)
    print("\nDone!")


if __name__ == "__main__":
    main()

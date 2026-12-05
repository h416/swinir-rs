# swinir-rs

AI video/image upscaling on Apple Silicon using [SwinIR](https://github.com/JingyunLiang/SwinIR) (Swin Transformer for Image Restoration) or [ESC-Real](https://github.com/dslisleedh/ESC) (ICCV 2025). Powered by TorchScript and [tch-rs](https://github.com/LaurentMazare/tch-rs) with MPS GPU acceleration.

## Features

- **SwinIR super-resolution** -- x2 and x4 upscaling for real-world video and PNG images
- **ESC-Real super-resolution** -- a lighter real-world model, about 2.6-2.8x faster than SwinIR on MPS with comparable quality (x4 model; x2 output is downscaled on the GPU)
- **MPS GPU acceleration** -- runs on Apple Silicon GPU via Metal Performance Shaders
- **BFloat16 / Float16 inference** -- optional BF16 or FP16 mode with compatible TorchScript models; performance depends on the model and hardware
- **Tiled processing** -- handles large frames with configurable tile size and overlap blending
- **ffmpeg fallback** -- bicubic, lanczos, and spline algorithms via ffmpeg (no GPU required)
- **Self-contained binary** -- libtorch dylibs are bundled automatically; no `DYLD_LIBRARY_PATH` or venv needed

## Requirements

- Apple Silicon Mac (tested only on M5 Max with macOS 27; libtorch 2.15 requires macOS 14 or later)
- Rust toolchain
- ffmpeg (`brew install ffmpeg`)
- Python 3.10 or later + PyTorch 2.15.0 (for building and model export)

## Setup

```bash
git clone https://github.com/h416/swinir-rs.git
cd swinir-rs
```

### 1. Download pre-traced models

Download the BF16-compatible TorchScript models from [GitHub Releases](https://github.com/h416/swinir-rs/releases/tag/v0.2.0) and place them in `weights/`:

```bash
curl -L -o weights/swinir_real_x2_traced.pt https://github.com/h416/swinir-rs/releases/download/v0.2.0/swinir_real_x2_traced.pt
curl -L -o weights/swinir_real_x4_traced.pt https://github.com/h416/swinir-rs/releases/download/v0.2.0/swinir_real_x4_traced.pt
```

For ESC-Real (`-a esc`), download the TorchScript model from [v0.3.1](https://github.com/h416/swinir-rs/releases/tag/v0.3.1):

```bash
curl -L -o weights/esc_real_x4_traced.pt https://github.com/h416/swinir-rs/releases/download/v0.3.1/esc_real_x4_traced.pt
```

It is converted from the official [ESC](https://github.com/dslisleedh/ESC) `ESC_Real_X4_GAN.pth` weights, distributed under the MIT License (see [licenses/ESC-LICENSE](licenses/ESC-LICENSE)).

Alternatively, export models yourself (see [Model Export](#model-export) and [ESC-Real](#esc-real) below).

### 2. Build

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install torch==2.15.0
LIBTORCH_USE_PYTORCH=1 cargo build --release
```

tch 0.27.0 requires libtorch 2.15.0. On Apple Silicon, torch-sys 0.27.0's automatic downloader looks for an older wheel filename that PyTorch 2.15.0 does not publish, so use the Python installation above when building. Activate the venv and set `LIBTORCH_USE_PYTORCH=1` for subsequent Cargo builds and tests as well.

The build script copies dylibs to `target/release/lib/` and sets rpath. The resulting binary needs neither the venv nor `DYLD_LIBRARY_PATH` at runtime.

## Usage

```bash
./target/release/swinir-rs INPUT OUTPUT SCALE [OPTIONS]
```

### Arguments

| Argument | Description |
|----------|-------------|
| `INPUT`  | Input file path (MP4 or PNG) |
| `OUTPUT` | Output file path (MP4 or PNG) |
| `SCALE`  | Scale factor: `x2`, `x3`, `x4` |

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `-a`, `--algorithm` | `swinir` | Algorithm: `swinir`, `esc`, `bicubic`, `lanczos`, `spline` |
| `--crf` | `18` | Output quality (0 = lossless, 51 = lowest) |
| `-m`, `--model` | auto | Custom TorchScript model path (.pt). Default: `weights/swinir_real_x{scale}_traced.pt` (swinir) or `weights/esc_real_x4_traced.pt` (esc) |
| `--tile-size` | `256` | Tile size for AI models (must be multiple of 8, 0 = no tiling) |
| `--bf16` | off | Use BFloat16 precision (requires a BF16-compatible TorchScript model) |
| `--fp16` | off | Use Float16 precision (ESC-Real only; SwinIR overflows FP16, use `--bf16`) |
| `--profile` | off | Print per-frame profiling breakdown |

### Tile Size

`--tile-size` controls how the frame is split for processing. Setting it to the shorter side of the input video reduces tiling overhead and improves speed.

For example, with a 640x360 input:
```bash
# Match the shorter side (360), rounded down to a multiple of 8
./target/release/swinir-rs input.mp4 output.mp4 x2 --tile-size 360
```

Use `--tile-size 0` to process the entire frame at once (requires more GPU memory).

### Examples

```bash
# SwinIR x2 upscale (default algorithm)
./target/release/swinir-rs input.mp4 output.mp4 x2

# SwinIR x4 upscale with high quality
./target/release/swinir-rs input.mp4 output.mp4 x4 --crf 12

# BFloat16 inference (requires a compatible model)
./target/release/swinir-rs input.mp4 output.mp4 x2 --bf16

# ESC-Real (faster) with FP16
./target/release/swinir-rs input.mp4 output.mp4 x2 -a esc --fp16 --tile-size 0

# lanczos interpolation via ffmpeg (no GPU needed)
./target/release/swinir-rs input.mp4 output.mp4 x2 -a lanczos

# PNG image upscale (SwinIR or ESC-Real)
./target/release/swinir-rs input.png output.png x2
./target/release/swinir-rs input.png output.png x4 --bf16
./target/release/swinir-rs input.png output.png x4 -a esc --fp16
```

## Algorithms

| Algorithm | Method | GPU | Supported scales |
|-----------|--------|-----|------------------|
| `bicubic` | ffmpeg `-vf scale` | No | x2, x3, x4 |
| `lanczos` | ffmpeg `-vf scale` | No | x2, x3, x4 |
| `spline`  | ffmpeg `-vf scale` | No | x2, x3, x4 |
| `swinir`  | TorchScript inference | MPS (auto) | x2, x4 |
| `esc`     | TorchScript inference | MPS (auto) | x2, x4 (x4 model; x2 by 2x2 average downscale) |

AI models automatically use the MPS GPU when available, falling back to CPU otherwise.

The model's native scale is detected at load time. When it is a multiple of the requested scale (e.g. a x4 model with `x2`), the output is average-pooled on the GPU before blending.

## Performance

640x360 input, Apple M5 Max, steady-state per frame (model loading excluded):

| Model | Scale | Precision | Tile | Speed |
|-------|-------|-----------|------|-------|
| SwinIR | x2 | FP32 | 360 | 4.60 s/frame |
| SwinIR | x2 | BF16 | 360 | 2.64 s/frame |
| SwinIR | x4 | BF16 | 360 | 2.79 s/frame |
| ESC-Real | x4 | BF16 | 360 | 1.01 s/frame |
| ESC-Real | x4 | FP16 | 360 | 1.07 s/frame |
| ESC-Real | x2 | FP16 | 360 | 1.05 s/frame |
| ESC-Real | x2 | FP16 | 0 (whole frame) | 0.97 s/frame |
| ESC-Real | x2 | BF16 | 0 (whole frame) | 0.96 s/frame |

ESC-Real's window attention has 16-dim heads. On MPS, `scaled_dot_product_attention` only takes its fast path for 32/64-dim heads (64 measured fastest: 0.93 s vs 1.01 s per 640x360 inference), so the exported model zero-pads q/k/v from 16 to 64 dims (the zeros add nothing to q·k and the extra output dims are dropped, so the result is unchanged). This makes the v0.3.1 model about 1.8x faster than v0.3.0 (1.74 → 0.97 s/frame at x2 FP16 whole frame). The v0.3.0 model file still works but runs at the old speed; re-download it from v0.3.1.

## Model Export

If you want to export the TorchScript models yourself instead of downloading them:

Export is a model creation/update step, not a setup step required on every Mac. Models exported by this script on MPS embed MPS device information; portability to CPU-only environments is not guaranteed.

1. Install Python dependencies:
   ```bash
   python -m pip install torch==2.15.0 torchvision==0.29.2 timm
   ```

2. Download SwinIR pretrained weights from the [official repository](https://github.com/JingyunLiang/SwinIR/releases):
   - `003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x2_GAN.pth` -> `weights/swinir_real_x2_gan.pth`
   - `003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth` -> `weights/swinir_real_x4_gan.pth`

3. Run the export script:
   ```bash
   python scripts/export_torchscript.py
   ```

   This generates `weights/swinir_real_x2_traced.pt` and `weights/swinir_real_x4_traced.pt`.

The exporter checks FP32 output and BF16 inference after loading the saved model at 128x128 and 256x256. Existing models are backed up as `*_traced.backup.pt` before replacement. Both precisions use the same `.pt` file. Older models may contain a Float32 attention mask that causes `Expected arguments of same type but got Float and BFloat16` with `--bf16`; rebuild those models with the updated exporter.

If you already have the `.pt` models but not the original `.pth` weights, reuse their learned weights:

```bash
python scripts/export_torchscript.py --from-torchscript
```

### ESC-Real

[ESC](https://github.com/dslisleedh/ESC) (Emulating Self-attention with Convolution, ICCV 2025, MIT License) replaces most self-attention with convolutions. `scripts/network_esc_real.py` is an inference-only port of `ESCReal` without einops/basicsr, computing attention with the exact relative position bias. The 16-dim attention heads are zero-padded to 64 so that MPS `scaled_dot_product_attention` takes its fast path (the result is unchanged; the official FlexAttention/FlashBias paths are CUDA-only).

1. Download `ESC_Real_X4_GAN.pth` (or `ESC_Real_X4_MSE.pth` for higher fidelity) from the [ESC releases](https://github.com/dslisleedh/ESC/releases/tag/1.0.0) into `weights/`:
   ```bash
   curl -L -o weights/ESC_Real_X4_GAN.pth https://github.com/dslisleedh/ESC/releases/download/1.0.0/ESC_Real_X4_GAN.pth
   ```

2. Export (only PyTorch is required):
   ```bash
   python scripts/export_esc_torchscript.py
   ```

   This generates `weights/esc_real_x4_traced.pt` (about 10 MB) and checks FP32 output at several sizes (including sizes that are not multiples of the 32px attention window) and BF16/FP16 inference after loading the saved model.

## How It Works

### Video (MP4)
1. Extract video frames as PNG using ffmpeg (with VideoToolbox hardware decoding)
2. Upscale each frame through the TorchScript model (SwinIR or ESC-Real) on MPS GPU
3. Extract audio from the original video
4. Recombine upscaled frames + audio into the output MP4

### Image (PNG)
1. Load the PNG image
2. Upscale through the TorchScript model (SwinIR or ESC-Real) on MPS GPU
3. Save the upscaled image directly

For large frames/images, the tiled processing mode splits into overlapping tiles, processes them individually, and blends the results using linear weighting in the overlap regions.

## License

Apache-2.0

## Acknowledgments

- [SwinIR](https://github.com/JingyunLiang/SwinIR) by Liang et al. -- the original SwinIR model and pretrained weights
- [ESC](https://github.com/dslisleedh/ESC) by Lee et al. (MIT License, see [licenses/ESC-LICENSE](licenses/ESC-LICENSE)) -- the ESC-Real model and pretrained weights; `scripts/network_esc_real.py` is adapted from it
- [tch-rs](https://github.com/LaurentMazare/tch-rs) -- Rust bindings for PyTorch/libtorch
- [Claude Code](https://claude.ai/code) -- AI coding assistant used in development

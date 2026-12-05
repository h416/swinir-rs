mod ffmpeg;
mod inference;
mod pipeline;

use anyhow::Result;
use clap::Parser;
use std::path::{Path, PathBuf};

use inference::Precision;
use pipeline::ModelKind;

const FFMPEG_ALGORITHMS: &[&str] = &["bicubic", "lanczos", "spline"];

#[derive(Parser)]
#[command(about = "Upscale video")]
struct Cli {
    /// Input MP4 path
    input: PathBuf,
    /// Output MP4 path
    output: PathBuf,
    /// Scale factor (x2, x3, x4)
    scale: String,
    /// Upscale algorithm (esc, swinir, bicubic, lanczos, spline)
    #[arg(short = 'a', long = "algorithm", default_value = "esc")]
    algorithm: String,
    /// Output quality (0=lossless, 18=visually near-lossless)
    #[arg(long, default_value_t = 18)]
    crf: u32,
    /// TorchScript model path (.pt). Defaults to weights/esc_real_x4_traced.pt (esc)
    /// or weights/swinir_real_x{scale}_traced.pt (swinir)
    #[arg(short = 'm', long = "model")]
    model: Option<PathBuf>,
    /// Tile size for AI models (must be multiple of 8, 0 = whole frame).
    /// Use e.g. 256 if a large input runs out of GPU memory
    #[arg(long = "tile-size", default_value_t = 0)]
    tile_size: u32,
    /// Print per-frame profiling breakdown (first frame only)
    #[arg(long)]
    profile: bool,
    /// Use Float32 precision (default for swinir)
    #[arg(long, group = "precision")]
    fp32: bool,
    /// Use BFloat16 precision (faster, lower memory)
    #[arg(long, group = "precision")]
    bf16: bool,
    /// Use Float16 precision (default for esc; SwinIR does not support it)
    #[arg(long, group = "precision")]
    fp16: bool,
}

fn parse_scale(s: &str) -> Result<u32> {
    match s {
        "x2" => Ok(2),
        "x3" => Ok(3),
        "x4" => Ok(4),
        _ => anyhow::bail!("Unsupported scale factor: {} (only x2, x3, x4)", s),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let factor = parse_scale(&cli.scale)?;
    let requested_precision = Precision::from_flags(cli.fp32, cli.bf16, cli.fp16);
    let model_kind = ModelKind::from_algorithm(&cli.algorithm);
    let precision = model_kind
        .map(|kind| requested_precision.unwrap_or(kind.default_precision()))
        .unwrap_or(Precision::Fp32);

    let is_png = |p: &Path| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("png"));
    if is_png(&cli.input) && is_png(&cli.output) {
        let Some(kind) = model_kind else {
            anyhow::bail!("PNG image upscaling only supports the swinir and esc algorithms");
        };
        pipeline::model_image_scale(
            kind,
            &cli.input,
            &cli.output,
            factor,
            cli.model.as_deref(),
            Some(cli.tile_size),
            cli.profile,
            precision,
        )?;
    } else if FFMPEG_ALGORITHMS.contains(&cli.algorithm.as_str()) {
        ffmpeg::ffmpeg_scale(&cli.input, &cli.output, factor, &cli.algorithm, cli.crf)?;
    } else if let Some(kind) = model_kind {
        pipeline::model_video_scale(
            kind,
            &cli.input,
            &cli.output,
            factor,
            cli.crf,
            cli.model.as_deref(),
            Some(cli.tile_size),
            cli.profile,
            precision,
        )?;
    } else {
        anyhow::bail!(
            "Unsupported algorithm: {} (esc, swinir, bicubic, lanczos, spline)",
            cli.algorithm
        );
    }

    Ok(())
}

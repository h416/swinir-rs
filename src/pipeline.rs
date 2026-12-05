use anyhow::{Context, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::ffmpeg;
use crate::inference::{Precision, Upscaler};

/// Super-resolution model family
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelKind {
    SwinIR,
    /// ESC-Real (x4 only; x2 output is produced by downscaling the x4 output)
    Esc,
}

impl ModelKind {
    pub fn from_algorithm(name: &str) -> Option<Self> {
        match name {
            "swinir" => Some(ModelKind::SwinIR),
            "esc" => Some(ModelKind::Esc),
            _ => None,
        }
    }

    /// Precision used when no --fp32/--bf16/--fp16 flag is given.
    /// SwinIR overflows in FP16, so it keeps FP32.
    pub fn default_precision(self) -> Precision {
        match self {
            ModelKind::SwinIR => Precision::Fp32,
            ModelKind::Esc => Precision::Fp16,
        }
    }

    fn label(self) -> &'static str {
        match self {
            ModelKind::SwinIR => "SwinIR",
            ModelKind::Esc => "ESC-Real",
        }
    }

    fn default_model_file(self, factor: u32) -> String {
        match self {
            ModelKind::SwinIR => format!("swinir_real_x{}_traced.pt", factor),
            ModelKind::Esc => "esc_real_x4_traced.pt".to_string(),
        }
    }

    fn export_script(self) -> &'static str {
        match self {
            ModelKind::SwinIR => "scripts/export_torchscript.py",
            ModelKind::Esc => "scripts/export_esc_torchscript.py",
        }
    }
}

/// Resolve the TorchScript model path from an optional override or default search paths.
fn resolve_model_path(
    model_override: Option<&Path>,
    kind: ModelKind,
    factor: u32,
) -> Result<PathBuf> {
    if let Some(p) = model_override {
        let path = p.to_path_buf();
        if !path.exists() {
            anyhow::bail!("TorchScript model not found: {}", path.display());
        }
        return Ok(path);
    }
    let file_name = kind.default_model_file(factor);

    let exe_dir = std::env::current_exe()
        .context("Failed to get executable path")?
        .parent()
        .context("Executable parent directory not found")?
        .to_path_buf();
    let mut candidates: Vec<PathBuf> =
        ["weights", "../weights", "../../weights", "../../../weights"]
            .iter()
            .map(|d| exe_dir.join(d).join(&file_name))
            .collect();
    // Development fallback: the project's weights/ directory (path fixed at build time)
    candidates.push(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("weights")
            .join(&file_name),
    );

    if let Some(path) = candidates.iter().find(|p| p.exists()) {
        return Ok(path.clone());
    }
    let mut searched: Vec<String> = Vec::new();
    for p in &candidates {
        let line = format!("  {}", normalize_path(p).display());
        if !searched.contains(&line) {
            searched.push(line);
        }
    }
    anyhow::bail!(
        "TorchScript model not found: {}\nSearched:\n{}\nDownload it from GitHub Releases (see README) \
         into weights/, or run {}.",
        file_name,
        searched.join("\n"),
        kind.export_script()
    )
}

/// Resolve "." and ".." components lexically (the path need not exist).
fn normalize_path(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            Component::CurDir => {}
            other => out.push(other),
        }
    }
    out
}

/// Common argument checks; returns the resolved model path.
fn prepare_model(
    kind: ModelKind,
    factor: u32,
    model_override: Option<&Path>,
    tile_size: Option<u32>,
    precision: Precision,
) -> Result<PathBuf> {
    if kind == ModelKind::SwinIR && precision == Precision::Fp16 {
        // SwinIR-M activations reach ~2e5 in the last RSTB, beyond FP16's max (65504).
        anyhow::bail!("SwinIR overflows in FP16 and produces black output. Use --bf16 instead.");
    }
    if factor != 2 && factor != 4 {
        anyhow::bail!(
            "{} does not support x{}. Only x2/x4 are supported.",
            kind.label(),
            factor
        );
    }
    if let Some(ts) = tile_size
        && ts != 0
        && !ts.is_multiple_of(8)
    {
        anyhow::bail!(
            "Tile size must be 0 (no tiling) or a multiple of 8, got {}",
            ts
        );
    }
    let model_path = resolve_model_path(model_override, kind, factor)?;
    println!("  Model: {}", model_path.display());
    Ok(model_path)
}

#[allow(clippy::too_many_arguments)]
pub fn model_image_scale(
    kind: ModelKind,
    input: &Path,
    output: &Path,
    factor: u32,
    model_override: Option<&Path>,
    tile_size: Option<u32>,
    profile: bool,
    precision: Precision,
) -> Result<()> {
    println!(
        "{} x{} {}: {} -> {}",
        kind.label(),
        factor,
        precision.label(),
        input.display(),
        output.display()
    );

    let model_path = prepare_model(kind, factor, model_override, tile_size, precision)?;

    println!("Loading model...");
    let mut model = Upscaler::new(&model_path, factor, tile_size, profile, precision)?;

    let img = image::open(input)
        .with_context(|| format!("Failed to load image: {}", input.display()))?
        .to_rgb8();

    println!("Upscaling...");
    let start = Instant::now();
    let upscaled = model.upscale(&img)?;
    let elapsed = start.elapsed();
    println!("Upscaling done ({:.2}s)", elapsed.as_secs_f64());

    upscaled
        .save(output)
        .with_context(|| format!("Failed to save image: {}", output.display()))?;

    println!("Done: {}", output.display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn model_video_scale(
    kind: ModelKind,
    input: &Path,
    output: &Path,
    factor: u32,
    crf: u32,
    model_override: Option<&Path>,
    tile_size: Option<u32>,
    profile: bool,
    precision: Precision,
) -> Result<()> {
    let info = ffmpeg::get_video_info(input)?;
    println!(
        "{} x{} crf={} {}: {} -> {}",
        kind.label(),
        factor,
        crf,
        precision.label(),
        input.display(),
        output.display()
    );
    println!(
        "  {}x{} -> {}x{}, FPS: {}, Frames: {}, Audio: {}",
        info.width,
        info.height,
        info.width * factor,
        info.height * factor,
        info.fps,
        info.nb_frames,
        if info.has_audio { "yes" } else { "no" }
    );

    let model_path = prepare_model(kind, factor, model_override, tile_size, precision)?;

    println!("Loading model...");
    let mut model = Upscaler::new(&model_path, factor, tile_size, profile, precision)?;

    let tmpdir = tempfile::tempdir().context("Failed to create temporary directory")?;
    println!("Temporary directory: {}", tmpdir.path().display());
    let frames_dir = tmpdir.path().join("frames");
    std::fs::create_dir(&frames_dir)?;

    // Extract audio before upscaling so it can be passed directly to the encoder
    let audio_path = if info.has_audio {
        println!("Extracting audio...");
        let p = tmpdir.path().join("audio.aac");
        ffmpeg::extract_audio(input, &p)?;
        Some(p)
    } else {
        None
    };

    // Extract frames
    println!("Extracting frames...");
    ffmpeg::extract_frames(input, &frames_dir, &info.fps)?;

    let mut frame_files: Vec<_> = std::fs::read_dir(&frames_dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "png"))
        .collect();
    frame_files.sort();

    let total = frame_files.len();
    println!("  Extracted {} frames", total);

    // Start encoder: upscaled frames are piped directly to ffmpeg (no temp files)
    let out_width = info.width * factor;
    let out_height = info.height * factor;
    println!(
        "Encoding: {}x{} -> {}x{}",
        info.width, info.height, out_width, out_height
    );
    let mut encoder = ffmpeg::start_encoder(
        out_width,
        out_height,
        &info.fps,
        crf,
        audio_path.as_deref(),
        output,
    )?;
    let mut encoder_stdin = encoder
        .stdin
        .take()
        .context("Failed to get encoder stdin")?;

    // Upscale frames and pipe directly to encoder
    let upscale_start = Instant::now();
    for frame_path in &frame_files {
        let img = image::open(frame_path)
            .with_context(|| format!("Failed to load frame: {}", frame_path.display()))?
            .to_rgb8();

        let upscaled = model.upscale(&img)?;

        encoder_stdin
            .write_all(upscaled.as_raw())
            .context("Failed to write frame to encoder")?;

        // Delete original frame to free disk space
        std::fs::remove_file(frame_path)?;
    }
    let total_elapsed = upscale_start.elapsed();
    println!(
        "Upscaling: {}/{} done ({:.1}s, avg {:.2}s/frame)",
        total,
        total,
        total_elapsed.as_secs_f64(),
        total_elapsed.as_secs_f64() / total as f64,
    );

    // Close stdin to signal end of stream, then wait for encoder to finish
    drop(encoder_stdin);
    let status = encoder.wait().context("Failed to wait for encoder")?;
    if !status.success() {
        anyhow::bail!("Encoder process failed");
    }

    println!("Done: {}", output.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_path() {
        assert_eq!(
            normalize_path(Path::new("/a/b/target/release/../../weights/m.pt")),
            PathBuf::from("/a/b/weights/m.pt")
        );
        assert_eq!(
            normalize_path(Path::new("/a/./b/../c")),
            PathBuf::from("/a/c")
        );
        assert_eq!(normalize_path(Path::new("../x")), PathBuf::from("../x"));
    }
}

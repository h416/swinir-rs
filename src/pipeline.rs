use anyhow::{Context, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::ffmpeg;
use crate::inference::SwinIRModel;

/// Resolve the TorchScript model path from an optional override or default search paths.
fn resolve_model_path(model_override: Option<&Path>, factor: u32) -> Result<PathBuf> {
    if let Some(p) = model_override {
        let path = p.to_path_buf();
        if !path.exists() {
            anyhow::bail!(
                "TorchScript model not found: {}\nPlease run export_torchscript.py first.",
                path.display()
            );
        }
        return Ok(path);
    }

    let exe_dir = std::env::current_exe()
        .context("Failed to get executable path")?
        .parent()
        .context("Executable parent directory not found")?
        .to_path_buf();
    let candidates = [
        exe_dir.join("weights"),
        exe_dir.join("../weights"),
        exe_dir.join("../../weights"),
        exe_dir.join("../../../weights"),
    ];
    let model_path = candidates
        .iter()
        .map(|c| c.join(format!("swinir_real_x{}_traced.pt", factor)))
        .find(|p| p.exists())
        .unwrap_or_else(|| {
            // Final fallback: CARGO_MANIFEST_DIR (for development)
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .join("weights")
                .join(format!("swinir_real_x{}_traced.pt", factor))
        });

    if !model_path.exists() {
        anyhow::bail!(
            "TorchScript model not found: {}\nPlease run export_torchscript.py first.",
            model_path.display()
        );
    }
    Ok(model_path)
}

pub fn swinir_image_scale(
    input: &Path,
    output: &Path,
    factor: u32,
    model_override: Option<&Path>,
    tile_size: Option<u32>,
    profile: bool,
    bf16: bool,
) -> Result<()> {
    if factor != 2 && factor != 4 {
        anyhow::bail!(
            "SwinIR does not support x{}. Only x2/x4 are supported.",
            factor
        );
    }

    let precision = if bf16 { "BF16" } else { "FP32" };
    println!(
        "SwinIR x{} {}: {} -> {}",
        factor,
        precision,
        input.display(),
        output.display()
    );

    let model_path = resolve_model_path(model_override, factor)?;

    if let Some(ts) = tile_size {
        if ts != 0 && ts % 8 != 0 {
            anyhow::bail!(
                "Tile size must be 0 (no tiling) or a multiple of 8, got {}",
                ts
            );
        }
    }

    println!("Loading model...");
    let mut model = SwinIRModel::new(&model_path, factor, tile_size, profile, bf16)?;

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

pub fn swinir_scale(
    input: &Path,
    output: &Path,
    factor: u32,
    crf: u32,
    model_override: Option<&Path>,
    tile_size: Option<u32>,
    profile: bool,
    bf16: bool,
) -> Result<()> {
    if factor != 2 && factor != 4 {
        anyhow::bail!(
            "SwinIR does not support x{}. Only x2/x4 are supported.",
            factor
        );
    }

    let info = ffmpeg::get_video_info(input)?;
    let precision = if bf16 { "BF16" } else { "FP32" };
    println!(
        "SwinIR x{} crf={} {}: {} -> {}",
        factor,
        crf,
        precision,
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

    let model_path = resolve_model_path(model_override, factor)?;

    if let Some(ts) = tile_size {
        if ts != 0 && ts % 8 != 0 {
            anyhow::bail!(
                "Tile size must be 0 (no tiling) or a multiple of 8, got {}",
                ts
            );
        }
    }

    println!("Loading model...");
    let mut model = SwinIRModel::new(&model_path, factor, tile_size, profile, bf16)?;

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

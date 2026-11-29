use std::env;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use sysinfo::{Pid, ProcessesToUpdate, System};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_SHADER_RESOURCE, D3D11_SUBRESOURCE_DATA, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};

use autocrop::config::{
    AiFilterConfig, ColorChannelOrder, ExecutionProviderChoice, ModelArchitecture,
    PngCompressionLevel, PngEncoderBackend,
};
use autocrop::filtering::batch::{BatchFilterRequest, run_batch_filtering_blocking};
use autocrop::filtering::realtime::RealtimeFilter;
use autocrop::graphics::device::{D3D11GpuContext, enumerate_gpu_adapters};
use autocrop::graphics::texture::{FrameBufferPool, GpuCenterCropper};
use autocrop::inference::provider::probe_hardware_providers;
use autocrop::inference::runtime::InferenceEngine;
use autocrop::inference::test_model::build_synthetic_detector_onnx;
use autocrop::storage::png_encoder::encode_rgb24_png;
use autocrop::storage::writer::AtomicPngWriter;
use autocrop::telemetry::LatencyWindow;

fn main() {
    let args: Vec<String> = env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--inspect")
        && let Some(path) = args.get(pos + 1)
    {
        inspect_onnx_cli(Path::new(path));
        return;
    }
    let include_100k = args.iter().any(|a| a == "--100k" || a == "--full");

    println!("==================================================================");
    println!("AutoCrop Hardware Performance Benchmark (Real Local Measurements)");
    println!("==================================================================");

    let gpus = enumerate_gpu_adapters();
    for g in &gpus {
        println!(
            "GPU #{}: {} [{} | {} MB VRAM | software={}]",
            g.index,
            g.name,
            g.vendor_name(),
            g.dedicated_vram_mb,
            g.is_software
        );
    }

    let probe = probe_hardware_providers(None);
    println!(
        "ONNX Runtime: loaded={} | dll={:?} | DirectML={} CUDA={} TensorRT={} OpenVINO={} CPU={}",
        probe.runtime_loaded,
        probe.runtime_dll_path,
        probe.directml,
        probe.cuda,
        probe.tensorrt,
        probe.openvino,
        probe.cpu
    );
    println!();

    bench_gpu_crop();
    println!();
    bench_png_encoders();
    println!();
    bench_pipeline_targets();
    println!();
    bench_dataset_filtering(include_100k);
}

fn process_ram_mb() -> f64 {
    let mut sys = System::new();
    let pid = Pid::from_u32(std::process::id());
    sys.refresh_processes(ProcessesToUpdate::Some(&[pid]), true);
    sys.process(pid)
        .map(|p| p.memory() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0)
}

fn synthetic_frame_rgb(size: u32, seed: u8) -> Vec<u8> {
    let mut rgb = vec![0u8; (size * size * 3) as usize];
    for y in 0..size {
        for x in 0..size {
            let idx = ((y * size + x) * 3) as usize;
            // Realistic mixed gradients + edges + fine texture (non-trivial PNG compression).
            let block = (((x / 16) ^ (y / 16)) & 1) as u8;
            rgb[idx] = ((x.wrapping_mul(3).wrapping_add(seed as u32)) % 256) as u8;
            rgb[idx + 1] = ((y.wrapping_mul(5).wrapping_add(block as u32 * 40)) % 256) as u8;
            rgb[idx + 2] = (((x ^ y).wrapping_add(seed as u32)) % 256) as u8;
        }
    }
    rgb
}

fn bench_gpu_crop() {
    println!(
        "[1/4] Direct3D 11 GPU Center Crop Benchmark (1920x1080 BGRA -> CropSize x CropSize RGB24)"
    );
    let Ok(gpu) = D3D11GpuContext::new(None) else {
        println!("  Skipped: no Direct3D 11 hardware adapter available.");
        return;
    };

    let width = 1920u32;
    let height = 1080u32;
    let bgra = vec![128u8; (width * height * 4) as usize];
    let desc = D3D11_TEXTURE2D_DESC {
        Width: width,
        Height: height,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: 0,
        MiscFlags: 0,
    };
    let init = D3D11_SUBRESOURCE_DATA {
        pSysMem: bgra.as_ptr().cast(),
        SysMemPitch: width * 4,
        SysMemSlicePitch: 0,
    };
    let mut src_tex = None;
    unsafe {
        gpu.device
            .CreateTexture2D(&desc, Some(&init), Some(&mut src_tex))
            .expect("create benchmark texture");
    }
    let src_tex = src_tex.unwrap();

    for &crop_size in &[320u32, 640u32, 1024u32] {
        let mut cropper = GpuCenterCropper::new(gpu.device.clone(), gpu.context.clone(), crop_size)
            .expect("cropper");
        let pool = FrameBufferPool::new(4, (crop_size * crop_size * 3) as usize);

        for _ in 0..10 {
            let mut buf = pool.acquire();
            cropper
                .crop_to_rgb24(&src_tex, buf.as_mut_slice())
                .expect("warmup");
        }

        let iterations = 120usize;
        let mut win = LatencyWindow::new(iterations);
        let total_start = Instant::now();
        for _ in 0..iterations {
            let t0 = Instant::now();
            let mut buf = pool.acquire();
            cropper
                .crop_to_rgb24(&src_tex, buf.as_mut_slice())
                .expect("crop");
            win.push(t0.elapsed());
        }
        let total_s = total_start.elapsed().as_secs_f64();
        let s = win.summary();
        println!(
            "  {}x{}: avg={:.3}ms  p50={:.3}ms  p95={:.3}ms  p99={:.3}ms  max_fps={:.1}  ram={:.1}MB",
            crop_size,
            crop_size,
            s.avg_ms,
            s.p50_ms,
            s.p95_ms,
            s.p99_ms,
            iterations as f64 / total_s,
            process_ram_mb()
        );
    }
}

fn bench_png_encoders() {
    println!("[2/4] Lossless PNG Encoder Comparison (Native Rust png/fdeflate vs Windows WIC)");
    let backends = [
        (
            "Native UltraFast (fdeflate)",
            PngEncoderBackend::NativePng,
            PngCompressionLevel::UltraFast,
        ),
        (
            "Native Fast",
            PngEncoderBackend::NativePng,
            PngCompressionLevel::Fast,
        ),
        (
            "Native Balanced",
            PngEncoderBackend::NativePng,
            PngCompressionLevel::Balanced,
        ),
        (
            "Windows WIC PNG",
            PngEncoderBackend::WindowsImagingComponent,
            PngCompressionLevel::UltraFast,
        ),
    ];

    for &size in &[320u32, 640u32, 1024u32] {
        let rgb = synthetic_frame_rgb(size, 17);
        println!(
            "  Crop Size {}x{} (raw {:.1} KB):",
            size,
            size,
            rgb.len() as f64 / 1024.0
        );
        for &(name, backend, level) in &backends {
            let iterations = if size == 1024 { 20 } else { 40 };
            let mut win = LatencyWindow::new(iterations);
            let mut out = Vec::with_capacity(rgb.len());
            let total_start = Instant::now();
            let mut last_len = 0usize;
            for _ in 0..iterations {
                let t0 = Instant::now();
                encode_rgb24_png(&rgb, size, size, level, backend, &mut out).expect("encode");
                win.push(t0.elapsed());
                last_len = out.len();
            }
            let total_s = total_start.elapsed().as_secs_f64();
            let s = win.summary();
            let fps = iterations as f64 / total_s;
            let mb_s = (last_len as f64 * fps) / (1024.0 * 1024.0);
            println!(
                "    {:<28} avg={:>6.2}ms  p50={:>6.2}ms  p95={:>6.2}ms  p99={:>6.2}ms  {:>6.1} img/s  size={:>6.1}KB  ({:.1} MB/s)",
                name,
                s.avg_ms,
                s.p50_ms,
                s.p95_ms,
                s.p99_ms,
                fps,
                last_len as f64 / 1024.0,
                mb_s
            );
        }
    }
}

fn bench_pipeline_targets() {
    println!(
        "[3/4] Capture Pipeline Target Simulation (640x640, 10/30/60 FPS, AI Filter OFF vs ON)"
    );
    let bench_dir = env::temp_dir().join(format!("autocrop_bench_pipe_{}", std::process::id()));
    let _ = fs::remove_dir_all(&bench_dir);
    fs::create_dir_all(&bench_dir).expect("mkdir");

    let model_path = bench_dir.join("bench_detector.onnx");
    fs::write(&model_path, build_synthetic_detector_onnx(640, 640)).expect("write onnx");

    let ai_cfg = AiFilterConfig {
        enabled: true,
        realtime_enabled: true,
        model_path: Some(model_path),
        architecture: ModelArchitecture::Auto,
        input_width: 640,
        input_height: 640,
        color_order: ColorChannelOrder::Rgb,
        confidence_threshold: 0.50,
        iou_threshold: 0.45,
        min_object_count: 1,
        allowed_classes: vec![],
        provider: ExecutionProviderChoice::Auto,
        batch_size: 1,
        ..AiFilterConfig::default()
    };

    let frames: Vec<Vec<u8>> = (0..12)
        .map(|i| synthetic_frame_rgb(640, (i * 21) as u8))
        .collect();

    for ai_on in [false, true] {
        let mut rt_filter = if ai_on {
            match RealtimeFilter::from_config(&ai_cfg) {
                Ok(f) => Some(f),
                Err(err) => {
                    println!("  AI Filter ON skipped: {err}");
                    continue;
                }
            }
        } else {
            None
        };

        for &target_fps in &[10u32, 30u32, 60u32] {
            let out_dir = bench_dir.join(format!("run_ai{}_fps{}", u8::from(ai_on), target_fps));
            let writer = Arc::new(AtomicPngWriter::new(out_dir.clone(), 10).expect("writer"));
            let total_frames = (target_fps * 2) as usize; // 2-second paced run
            let interval = Duration::from_secs_f64(1.0 / target_fps as f64);

            let mut dropped = 0usize;
            let mut saved = 0usize;
            let mut lat_win = LatencyWindow::new(total_frames);
            let mut png_buf = Vec::with_capacity(512 * 1024);

            let run_start = Instant::now();
            for i in 0..total_frames {
                let scheduled = run_start + interval * (i as u32);
                let now = Instant::now();
                if now < scheduled {
                    std::thread::sleep(scheduled - now);
                } else if now.duration_since(scheduled) > interval * 2 {
                    dropped += 1;
                    continue;
                }

                let t0 = Instant::now();
                let rgb = &frames[i % frames.len()];
                let keep = if let Some(filter) = rt_filter.as_mut() {
                    let (state, _) = filter.evaluate_frame(rgb, 640, 640);
                    state.is_valid()
                } else {
                    true
                };
                if keep {
                    encode_rgb24_png(
                        rgb,
                        640,
                        640,
                        PngCompressionLevel::UltraFast,
                        PngEncoderBackend::NativePng,
                        &mut png_buf,
                    )
                    .expect("encode");
                    writer.write_png_atomic(&png_buf).expect("write");
                    saved += 1;
                }
                lat_win.push(t0.elapsed());
            }
            let elapsed = run_start.elapsed().as_secs_f64();
            let s = lat_win.summary();
            let drop_pct = (dropped as f64 / total_frames as f64) * 100.0;
            let actual_fps = (total_frames - dropped) as f64 / elapsed;
            println!(
                "  AI={:<3} Target={:>2} FPS -> Actual={:>5.1} FPS | Saved={:>3} | Dropped={:>4.1}% | avg={:.2}ms p95={:.2}ms p99={:.2}ms | RAM={:.1}MB",
                if ai_on { "ON" } else { "OFF" },
                target_fps,
                actual_fps,
                saved,
                drop_pct,
                s.avg_ms,
                s.p95_ms,
                s.p99_ms,
                process_ram_mb()
            );
            let _ = fs::remove_dir_all(&out_dir);
        }
    }

    let _ = fs::remove_dir_all(&bench_dir);
}

fn bench_dataset_filtering(include_100k: bool) {
    println!(
        "[4/4] Batch Dataset Filtering Benchmark (Parallel PNG Decode + Batched ONNX Inference)"
    );
    let bench_dir = env::temp_dir().join(format!("autocrop_bench_ds_{}", std::process::id()));
    let _ = fs::remove_dir_all(&bench_dir);
    fs::create_dir_all(&bench_dir).expect("mkdir");

    let model_path = bench_dir.join("ds_detector.onnx");
    fs::write(&model_path, build_synthetic_detector_onnx(320, 320)).expect("write onnx");

    let ai_cfg = AiFilterConfig {
        enabled: true,
        realtime_enabled: false,
        model_path: Some(model_path),
        architecture: ModelArchitecture::Auto,
        input_width: 320,
        input_height: 320,
        color_order: ColorChannelOrder::Rgb,
        confidence_threshold: 0.50,
        iou_threshold: 0.45,
        min_object_count: 1,
        allowed_classes: vec![0],
        provider: ExecutionProviderChoice::Auto,
        batch_size: 16,
        ..AiFilterConfig::default()
    };

    if let Err(err) = InferenceEngine::load(&ai_cfg) {
        println!("  Skipped dataset filtering benchmark: {err}");
        let _ = fs::remove_dir_all(&bench_dir);
        return;
    }

    let mut valid_png = Vec::new();
    let mut invalid_png = Vec::new();
    let red_rgb = vec![240u8; 320 * 320 * 3];
    let dark_rgb = vec![10u8; 320 * 320 * 3];
    encode_rgb24_png(
        &red_rgb,
        320,
        320,
        PngCompressionLevel::UltraFast,
        PngEncoderBackend::NativePng,
        &mut valid_png,
    )
    .expect("encode valid");
    encode_rgb24_png(
        &dark_rgb,
        320,
        320,
        PngCompressionLevel::UltraFast,
        PngEncoderBackend::NativePng,
        &mut invalid_png,
    )
    .expect("encode invalid");

    let scales: Vec<usize> = if include_100k {
        vec![1_000, 10_000, 100_000]
    } else {
        vec![1_000, 10_000]
    };

    for count in scales {
        let ds_folder = bench_dir.join(format!("ds_{count}"));
        let log_dir = bench_dir.join(format!("logs_{count}"));
        populate_dataset(&ds_folder, count, &valid_png, &invalid_png);

        let snap = run_batch_filtering_blocking(BatchFilterRequest {
            folder: ds_folder.clone(),
            include_subfolders: false,
            dry_run: true,
            decode_workers: 0,
            ai_config: ai_cfg.clone(),
            log_dir,
        })
        .expect("run batch bench");

        println!(
            "  {:>7} images: total={:>6.2}s | throughput={:>7.1} img/s | valid={} invalid={} err={} | EP={} | RAM={:.1}MB",
            count,
            snap.elapsed_seconds,
            snap.speed_imgs_per_sec,
            snap.valid_images,
            snap.invalid_images,
            snap.processing_errors,
            snap.active_provider,
            process_ram_mb()
        );
        let _ = fs::remove_dir_all(&ds_folder);
    }

    if !include_100k {
        println!(
            "  (Run `autocrop-bench --100k` to also run the 100,000-image dataset benchmark.)"
        );
    }

    let _ = fs::remove_dir_all(&bench_dir);
}

fn populate_dataset(dir: &Path, count: usize, valid_png: &[u8], invalid_png: &[u8]) {
    fs::create_dir_all(dir).expect("mkdir dataset");
    for i in 0..count {
        let path = dir.join(format!("img_{i:06}.png"));
        let bytes = if i % 2 == 0 { valid_png } else { invalid_png };
        fs::write(path, bytes).expect("seed png");
    }
}

fn inspect_onnx_cli(model_path: &Path) {
    use autocrop::inference::provider::get_or_init_environment;
    use ort::session::Session;
    use ort::session::builder::GraphOptimizationLevel;

    println!(
        "=== Raw ONNX Model Inspection: {} ===",
        model_path.display()
    );
    let (env, dll) = get_or_init_environment(None).expect("ORT env");
    println!("Loaded ORT DLL: {}", dll.display());

    let session = Session::builder(&env)
        .expect("builder")
        .with_optimization_level(GraphOptimizationLevel::All)
        .expect("opt")
        .commit_from_file(model_path)
        .expect("raw CPU load");

    println!("Inputs ({}):", session.inputs().len());
    for inp in session.inputs() {
        println!("  name={:?} dtype={:?}", inp.name(), inp.dtype());
    }
    println!("Outputs ({}):", session.outputs().len());
    for out in session.outputs() {
        println!("  name={:?} dtype={:?}", out.name(), out.dtype());
    }
    if let Ok(meta) = session.metadata() {
        println!(
            "Metadata: producer={:?} name={:?} desc={:?}",
            meta.producer(),
            meta.name(),
            meta.description()
        );
        if let Ok(keys) = meta.custom_keys() {
            println!("Custom metadata keys ({}):", keys.len());
            for k in keys {
                println!("  {k:?} = {:?}", meta.custom(&k));
            }
        }
    }
    drop(session);

    for provider in [
        ExecutionProviderChoice::Auto,
        ExecutionProviderChoice::DirectMl,
        ExecutionProviderChoice::Cpu,
    ] {
        println!("\n--- Testing InferenceEngine with {:?} ---", provider);
        let cfg = AiFilterConfig {
            enabled: true,
            model_path: Some(model_path.to_path_buf()),
            provider,
            ..AiFilterConfig::default()
        };
        match InferenceEngine::load(&cfg) {
            Ok(mut engine) => {
                println!("SUCCESS: {}", engine.info().summary_line());
                println!(
                    "Labels ({}): {:?}",
                    engine.info().labels.len(),
                    engine.info().labels
                );
                let frame = synthetic_frame_rgb(640, 42);
                let t0 = Instant::now();
                match engine.infer_single(&frame, 640, 640, 0.25, 0.45) {
                    Ok(dets) => println!(
                        "Inference OK in {:.2} ms -> {} detections",
                        t0.elapsed().as_secs_f64() * 1000.0,
                        dets.len()
                    ),
                    Err(e) => println!("Inference FAILED: {e}"),
                }
            }
            Err(e) => println!("Load FAILED: {e}"),
        }
    }
}

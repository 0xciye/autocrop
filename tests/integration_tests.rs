use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use tempfile::TempDir;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_SHADER_RESOURCE, D3D11_SUBRESOURCE_DATA, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};

use autocrop::capture::hotkey::parse_hotkey;
use autocrop::config::{
    AiFilterConfig, AppConfig, ColorChannelOrder, ExecutionProviderChoice, ModelArchitecture,
    PngCompressionLevel, PngEncoderBackend,
};
use autocrop::error::AppError;
use autocrop::filtering::batch::{BatchFilterRequest, BatchRunState, run_batch_filtering_blocking};
use autocrop::filtering::realtime::{RealtimeFilter, RealtimeRetention};
use autocrop::filtering::validation::{
    ValidationRule, ValidationState, max_negatives_to_keep, select_uniform_keep_mask,
    should_keep_negative_realtime, validate_detections,
};
use autocrop::graphics::crop::CenterCropRect;
use autocrop::graphics::device::D3D11GpuContext;
use autocrop::graphics::texture::{FrameBufferPool, GpuCenterCropper};
use autocrop::inference::adapters::{ResolvedAdapter, decode_batch_output, resolve_adapter};
use autocrop::inference::model::{load_labels_file, parse_onnx_metadata_names};
use autocrop::inference::postprocess::{Detection, compute_iou, nms_per_class};
use autocrop::inference::preprocess::{LetterboxMeta, preprocess_rgb24_nchw_f32};
use autocrop::inference::runtime::InferenceEngine;
use autocrop::inference::test_model::build_synthetic_detector_onnx;
use autocrop::storage::deletion::{safe_permanent_delete, scan_png_dataset};
use autocrop::storage::png_encoder::{decode_png_rgb24, encode_rgb24_png};
use autocrop::storage::writer::AtomicPngWriter;
use autocrop::telemetry::LatencyWindow;

fn solid_rgb(width: u32, height: u32, r: u8, g: u8, b: u8) -> Vec<u8> {
    let count = (width as usize) * (height as usize);
    let mut out = Vec::with_capacity(count * 3);
    for _ in 0..count {
        out.push(r);
        out.push(g);
        out.push(b);
    }
    out
}

fn write_solid_png(path: &std::path::Path, size: u32, r: u8, g: u8, b: u8) {
    let rgb = solid_rgb(size, size, r, g, b);
    let mut buf = Vec::new();
    encode_rgb24_png(
        &rgb,
        size,
        size,
        PngCompressionLevel::UltraFast,
        PngEncoderBackend::NativePng,
        &mut buf,
    )
    .expect("encode solid png");
    fs::write(path, &buf).expect("write solid png");
}

#[test]
fn center_crop_exact_1080p_and_odd_even_dimensions() {
    let r = CenterCropRect::compute(1920, 1080, 640).expect("valid 1080p crop");
    assert_eq!(r.left, 640);
    assert_eq!(r.top, 220);
    assert_eq!(r.right, 1280);
    assert_eq!(r.bottom, 860);
    assert_eq!(r.width(), 640);
    assert_eq!(r.height(), 640);

    // Odd dimensions use integer floor((Screen - Crop) / 2).
    let odd = CenterCropRect::compute(1921, 1081, 640).expect("valid odd crop");
    assert_eq!(odd.left, 640);
    assert_eq!(odd.top, 220);
    assert_eq!(odd.right, 1280);
    assert_eq!(odd.bottom, 860);

    let laptop = CenterCropRect::compute(1366, 768, 513).expect("valid odd crop size");
    assert_eq!(laptop.left, (1366 - 513) / 2);
    assert_eq!(laptop.top, (768 - 513) / 2);
    assert_eq!(laptop.width(), 513);
    assert_eq!(laptop.height(), 513);

    // Exact boundary fit (crop == min screen dimension).
    let exact = CenterCropRect::compute(1920, 1080, 1080).expect("exact height fit");
    assert_eq!(exact.left, 420);
    assert_eq!(exact.top, 0);
    assert_eq!(exact.bottom, 1080);
}

#[test]
fn center_crop_rejects_invalid_sizes() {
    assert!(matches!(
        CenterCropRect::compute(1920, 1080, 1081),
        Err(AppError::InvalidCropSize { .. })
    ));
    assert!(matches!(
        CenterCropRect::compute(1080, 1920, 1081),
        Err(AppError::InvalidCropSize { .. })
    ));
    assert!(matches!(
        CenterCropRect::compute(1920, 1080, 0),
        Err(AppError::InvalidCropSize { .. })
    ));
    assert!(matches!(
        CenterCropRect::compute(1920, 1080, 15),
        Err(AppError::InvalidCropSize { .. })
    ));
}

#[test]
fn png_encoders_native_and_wic_are_bit_exact_lossless() {
    let dir = TempDir::new().expect("tempdir");
    let size = 128u32;
    let mut rgb = Vec::with_capacity((size * size * 3) as usize);
    for y in 0..size {
        for x in 0..size {
            rgb.push(((x * 2) % 256) as u8);
            rgb.push(((y * 2) % 256) as u8);
            rgb.push(((x ^ y) % 256) as u8);
        }
    }

    let levels = [
        PngCompressionLevel::Uncompressed,
        PngCompressionLevel::UltraFast,
        PngCompressionLevel::Fast,
        PngCompressionLevel::Balanced,
        PngCompressionLevel::High,
    ];

    let mut encoded = Vec::new();
    for level in levels {
        encode_rgb24_png(
            &rgb,
            size,
            size,
            level,
            PngEncoderBackend::NativePng,
            &mut encoded,
        )
        .expect("native png encode");
        let path = dir.path().join(format!("native_{level:?}.png"));
        fs::write(&path, &encoded).expect("write png");
        let decoded = decode_png_rgb24(&path).expect("decode png");
        assert_eq!(decoded.width, size);
        assert_eq!(decoded.height, size);
        assert_eq!(decoded.rgb24, rgb, "lossless mismatch for {level:?}");
    }

    // Verify Windows Imaging Component lossless PNG roundtrip.
    encode_rgb24_png(
        &rgb,
        size,
        size,
        PngCompressionLevel::UltraFast,
        PngEncoderBackend::WindowsImagingComponent,
        &mut encoded,
    )
    .expect("WIC png encode");
    let wic_path = dir.path().join("wic.png");
    fs::write(&wic_path, &encoded).expect("write wic png");
    let decoded_wic = decode_png_rgb24(&wic_path).expect("decode wic png");
    assert_eq!(decoded_wic.width, size);
    assert_eq!(decoded_wic.height, size);
    assert_eq!(decoded_wic.rgb24, rgb, "WIC lossless pixel mismatch");
}

#[test]
fn atomic_writer_prevents_duplicate_filenames_and_enforces_disk_limit() {
    let dir = TempDir::new().expect("tempdir");
    let writer = Arc::new(AtomicPngWriter::new(dir.path().to_path_buf(), 1).expect("writer"));

    let rgb = solid_rgb(32, 32, 10, 20, 30);
    let mut png_bytes = Vec::new();
    encode_rgb24_png(
        &rgb,
        32,
        32,
        PngCompressionLevel::UltraFast,
        PngEncoderBackend::NativePng,
        &mut png_bytes,
    )
    .expect("encode");
    let png_bytes = Arc::new(png_bytes);

    let mut handles = Vec::new();
    for _ in 0..4 {
        let w = Arc::clone(&writer);
        let b = Arc::clone(&png_bytes);
        handles.push(std::thread::spawn(move || {
            let mut paths = Vec::new();
            for _ in 0..8 {
                paths.push(w.write_png_atomic(&b).expect("atomic write"));
            }
            paths
        }));
    }

    let mut all_paths = Vec::new();
    for h in handles {
        all_paths.extend(h.join().expect("thread join"));
    }
    assert_eq!(all_paths.len(), 32);

    let mut unique = std::collections::HashSet::new();
    for p in &all_paths {
        assert!(p.exists());
        assert!(
            p.file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .starts_with("capture_")
        );
        assert!(
            unique.insert(p.clone()),
            "duplicate filename produced: {}",
            p.display()
        );
    }

    // Verify no temporary .part files leaked.
    for entry in fs::read_dir(dir.path()).expect("read_dir") {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!name.ends_with(".part"), "leftover tmp file: {name}");
    }

    // Disk space protection rejects impossibly high minimum free space.
    let disk_err = AtomicPngWriter::new(dir.path().to_path_buf(), u64::MAX / 2);
    assert!(matches!(
        disk_err,
        Err(AppError::InsufficientDiskSpace { .. })
    ));
}

#[test]
fn yolo_adapters_postprocess_nms_and_validation_rules() {
    let meta = LetterboxMeta::compute(640, 640, 640, 640);
    let labels = vec!["person".to_string(), "car".to_string()];

    // YOLOv8 [1, 6, 2]: two overlapping person boxes (IoU > 0.45) -> NMS keeps higher score.
    let v8_data = vec![
        300.0, 305.0, // cx
        300.0, 305.0, // cy
        100.0, 100.0, // w
        100.0, 100.0, // h
        0.90, 0.75, // class 0 (person)
        0.05, 0.10, // class 1 (car)
    ];
    let v8_res = decode_batch_output(
        ResolvedAdapter::YoloV8ChannelFirst,
        &v8_data,
        &[1, 6, 2],
        &[meta],
        0.50,
        0.45,
        &labels,
    )
    .expect("v8 decode");
    assert_eq!(v8_res[0].len(), 1);
    assert_eq!(v8_res[0][0].class_id, 0);
    assert!((v8_res[0][0].confidence - 0.90).abs() < 1e-4);

    // YOLOv5 [1, 2, 7]: objectness * class score.
    let v5_data = vec![
        100.0, 100.0, 50.0, 50.0, 0.90, 0.10, 0.80, // obj*cls1 = 0.72 -> kept
        200.0, 200.0, 50.0, 50.0, 0.60, 0.50, 0.20, // obj*cls0 = 0.30 -> filtered
    ];
    let v5_res = decode_batch_output(
        ResolvedAdapter::YoloV5,
        &v5_data,
        &[1, 2, 7],
        &[meta],
        0.50,
        0.45,
        &labels,
    )
    .expect("v5 decode");
    assert_eq!(v5_res[0].len(), 1);
    assert_eq!(v5_res[0][0].class_id, 1);

    // YOLOv10 [1, 2, 6]: end-to-end xyxy, score, class_id.
    let v10_data = vec![
        10.0, 20.0, 110.0, 120.0, 0.88, 0.0, 200.0, 200.0, 300.0, 300.0, 0.25, 1.0,
    ];
    let v10_res = decode_batch_output(
        ResolvedAdapter::YoloV10PostNms,
        &v10_data,
        &[1, 2, 6],
        &[meta],
        0.50,
        0.45,
        &labels,
    )
    .expect("v10 decode");
    assert_eq!(v10_res[0].len(), 1);
    assert_eq!(v10_res[0][0].class_id, 0);

    // Validation rules: allowed classes, min object count, 3-state deletability.
    let dets = vec![
        Detection {
            x1: 0.0,
            y1: 0.0,
            x2: 50.0,
            y2: 50.0,
            confidence: 0.85,
            class_id: 0,
            class_name: Some("person".to_string()),
        },
        Detection {
            x1: 60.0,
            y1: 60.0,
            x2: 120.0,
            y2: 120.0,
            confidence: 0.42,
            class_id: 1,
            class_name: Some("car".to_string()),
        },
    ];
    let rule_all = ValidationRule {
        confidence_threshold: 0.50,
        min_object_count: 1,
        allowed_classes: vec![],
    };
    let s_valid = validate_detections(&dets, &rule_all);
    assert!(s_valid.is_valid());
    assert!(!s_valid.is_deletable());

    let rule_car_only = ValidationRule {
        confidence_threshold: 0.50,
        min_object_count: 1,
        allowed_classes: vec![1],
    };
    let s_invalid = validate_detections(&dets, &rule_car_only);
    assert!(s_invalid.is_deletable());

    let s_err = ValidationState::ProcessingError {
        error: "inference failure".to_string(),
    };
    assert!(!s_err.is_deletable());
    assert!(s_err.is_error());

    // Incompatible shape rejected cleanly.
    assert!(resolve_adapter(ModelArchitecture::Auto, &[1, 1000]).is_err());

    // IoU and NMS direct sanity check.
    assert!((compute_iou(&dets[0], &dets[0]) - 1.0).abs() < 1e-5);
    assert_eq!(compute_iou(&dets[0], &dets[1]), 0.0);
    let kept = nms_per_class(vec![dets[0].clone(), dets[0].clone()], 0.45);
    assert_eq!(kept.len(), 1);
}

#[test]
fn real_onnx_runtime_model_load_realtime_and_batch_safe_deletion() {
    let dir = TempDir::new().expect("tempdir");
    let model_path = dir.path().join("synthetic_detector.onnx");
    let onnx_bytes = build_synthetic_detector_onnx(64, 64);
    fs::write(&model_path, &onnx_bytes).expect("write onnx");

    let mut ai_cfg = AiFilterConfig {
        enabled: true,
        realtime_enabled: true,
        model_path: Some(model_path.clone()),
        architecture: ModelArchitecture::Auto,
        input_width: 64,
        input_height: 64,
        color_order: ColorChannelOrder::Rgb,
        confidence_threshold: 0.50,
        iou_threshold: 0.45,
        min_object_count: 1,
        allowed_classes: vec![0], // only red_target
        provider: ExecutionProviderChoice::Cpu,
        batch_size: 4,
        ..AiFilterConfig::default()
    };

    // 1. Load real ONNX Runtime session and verify metadata + warm-up.
    let engine = InferenceEngine::load(&ai_cfg).expect("load synthetic ONNX model");
    assert_eq!(engine.info().labels, vec!["red_target", "blue_target"]);
    assert_eq!(engine.info().adapter, ResolvedAdapter::YoloV8ChannelFirst);

    // 2. Real-time filter test: red passes, dark fails, blue fails when only class 0 allowed.
    let mut rt = RealtimeFilter::from_engine(
        engine,
        ValidationRule {
            confidence_threshold: 0.50,
            min_object_count: 1,
            allowed_classes: vec![0],
        },
        0.45,
    );
    let red_rgb = solid_rgb(64, 64, 240, 10, 10);
    let dark_rgb = solid_rgb(64, 64, 10, 10, 10);
    let blue_rgb = solid_rgb(64, 64, 10, 10, 240);

    let (res_red, _) = rt.evaluate_frame(&red_rgb, 64, 64);
    assert!(res_red.is_valid(), "bright red should pass class 0 filter");

    let (res_dark, _) = rt.evaluate_frame(&dark_rgb, 64, 64);
    assert!(res_dark.is_deletable(), "dark frame should be invalid");

    let (res_blue, _) = rt.evaluate_frame(&blue_rgb, 64, 64);
    assert!(
        res_blue.is_deletable(),
        "blue frame should fail class 0 filter"
    );

    // 3. Batch folder filtering test (Dry Run + Permanent Delete + error safety + scope safety).
    let dataset_dir = dir.path().join("dataset");
    let sub_dir = dataset_dir.join("nested");
    let log_dir = dir.path().join("logs");
    fs::create_dir_all(&sub_dir).expect("mkdir");

    let outside_png = dir.path().join("outside.png");
    write_solid_png(&outside_png, 64, 5, 5, 5);

    let valid_paths: Vec<PathBuf> = (0..3)
        .map(|i| {
            let p = dataset_dir.join(format!("valid_{i}.png"));
            write_solid_png(&p, 64, 245, 5, 5);
            p
        })
        .collect();
    let invalid_paths: Vec<PathBuf> = (0..3)
        .map(|i| {
            let p = dataset_dir.join(format!("invalid_{i}.png"));
            write_solid_png(&p, 64, 5, 5, 5);
            p
        })
        .collect();
    let corrupt_png = dataset_dir.join("corrupt.png");
    fs::write(&corrupt_png, b"not a valid png payload").expect("write corrupt");

    let non_png = dataset_dir.join("notes.txt");
    fs::write(&non_png, "keep me").expect("write txt");

    let nested_invalid = sub_dir.join("nested_dark.png");
    write_solid_png(&nested_invalid, 64, 5, 5, 5);

    // Scope guard must reject deleting outside folder or non-PNG files.
    let canon_root = fs::canonicalize(&dataset_dir).expect("canon");
    assert!(safe_permanent_delete(&canon_root, &outside_png, false).is_err());
    assert!(safe_permanent_delete(&canon_root, &non_png, false).is_err());
    assert!(safe_permanent_delete(&canon_root, &nested_invalid, false).is_err());
    assert!(outside_png.exists());

    // Dry Run must not delete any file.
    let dry_snap = run_batch_filtering_blocking(BatchFilterRequest {
        folder: dataset_dir.clone(),
        include_subfolders: false,
        dry_run: true,
        decode_workers: 2,
        ai_config: ai_cfg.clone(),
        log_dir: log_dir.clone(),
    })
    .expect("dry run batch");

    assert_eq!(dry_snap.state, BatchRunState::Completed);
    assert_eq!(dry_snap.total_images, 7);
    assert_eq!(dry_snap.valid_images, 3);
    assert_eq!(dry_snap.invalid_images, 3);
    assert_eq!(dry_snap.deleted_images, 0);
    assert_eq!(dry_snap.processing_errors, 1);
    for p in invalid_paths.iter().chain(valid_paths.iter()) {
        assert!(p.exists(), "dry run must preserve {}", p.display());
    }
    assert!(corrupt_png.exists());

    // Permanent Delete removes ONLY the 3 invalid PNGs in root; valid, corrupt, txt, nested untouched.
    let valid_original_bytes: Vec<Vec<u8>> = valid_paths
        .iter()
        .map(|p| fs::read(p).expect("read original"))
        .collect();

    let del_snap = run_batch_filtering_blocking(BatchFilterRequest {
        folder: dataset_dir.clone(),
        include_subfolders: false,
        dry_run: false,
        decode_workers: 2,
        ai_config: ai_cfg.clone(),
        log_dir: log_dir.clone(),
    })
    .expect("permanent delete batch");

    assert_eq!(del_snap.state, BatchRunState::Completed);
    assert_eq!(del_snap.valid_images, 3);
    assert_eq!(del_snap.invalid_images, 3);
    assert_eq!(del_snap.deleted_images, 3);
    assert_eq!(del_snap.processing_errors, 1);

    for (p, orig) in valid_paths.iter().zip(valid_original_bytes.iter()) {
        assert!(p.exists(), "valid image must be kept");
        assert_eq!(
            &fs::read(p).unwrap(),
            orig,
            "valid image must not be re-encoded"
        );
    }
    for p in &invalid_paths {
        assert!(!p.exists(), "invalid image must be permanently deleted");
    }
    assert!(
        corrupt_png.exists(),
        "corrupt image with ProcessingError must NEVER be deleted"
    );
    assert!(non_png.exists(), "non-PNG file must never be touched");
    assert!(
        nested_invalid.exists(),
        "subfolder PNG must not be touched when recursive is OFF"
    );
    assert!(outside_png.exists(), "outside file must never be touched");

    let audit_path = del_snap.audit_log_path.expect("audit log path");
    let audit_content = fs::read_to_string(&audit_path).expect("read audit log");
    assert_eq!(audit_content.lines().count(), 3);

    // 4. Incompatible/corrupt model must abort BEFORE deleting remaining images.
    let bad_model = dir.path().join("broken.onnx");
    fs::write(&bad_model, b"corrupt onnx bytes").expect("write bad model");
    ai_cfg.model_path = Some(bad_model);
    let fail_res = run_batch_filtering_blocking(BatchFilterRequest {
        folder: dataset_dir.clone(),
        include_subfolders: false,
        dry_run: false,
        decode_workers: 2,
        ai_config: ai_cfg,
        log_dir,
    });
    assert!(fail_res.is_err());
    for p in &valid_paths {
        assert!(p.exists(), "model load failure must not delete any image");
    }
}

#[test]
fn d3d11_gpu_center_crop_and_buffer_pool_reuse() {
    let Ok(gpu) = D3D11GpuContext::new(None) else {
        // Headless CI without D3D11 adapter: skip only if device creation is unsupported.
        return;
    };

    let width = 1920u32;
    let height = 1080u32;
    let crop_size = 640u32;
    let mut bgra = vec![0u8; (width * height * 4) as usize];

    // Paint the exact center 640x640 square (x: 640..1280, y: 220..860) with RGB(42, 180, 99) -> BGRA(99, 180, 42, 255).
    for y in 220..860 {
        for x in 640..1280 {
            let idx = ((y * width + x) * 4) as usize;
            bgra[idx] = 99;
            bgra[idx + 1] = 180;
            bgra[idx + 2] = 42;
            bgra[idx + 3] = 255;
        }
    }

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
            .expect("create GPU test texture");
    }
    let src_tex = src_tex.expect("src_tex");

    let mut cropper =
        GpuCenterCropper::new(gpu.device.clone(), gpu.context.clone(), crop_size).expect("cropper");
    let pool = FrameBufferPool::new(4, (crop_size * crop_size * 3) as usize);

    for _ in 0..20 {
        let mut buf = pool.acquire();
        let rect = cropper
            .crop_to_rgb24(&src_tex, buf.as_mut_slice())
            .expect("gpu crop");
        assert_eq!(rect.left, 640);
        assert_eq!(rect.top, 220);
        // Check first, center, and last pixel of cropped square.
        assert_eq!(&buf[0..3], &[42, 180, 99]);
        let mid = ((320 * 640 + 320) * 3) as usize;
        assert_eq!(&buf[mid..mid + 3], &[42, 180, 99]);
        let last = ((640 * 640 - 1) * 3) as usize;
        assert_eq!(&buf[last..last + 3], &[42, 180, 99]);
    }
}

#[test]
fn config_hotkey_labels_preprocess_and_latency_helpers() {
    let dir = TempDir::new().expect("tempdir");
    let cfg_path = dir.path().join("config.toml");

    let mut cfg = AppConfig::default();
    cfg.capture.set_fps(30.0);
    assert!((cfg.capture.capture_interval_ms - 33.33).abs() < 0.05);
    cfg.capture.set_interval_ms(200.0);
    assert!((cfg.capture.target_fps - 5.0).abs() < 0.05);

    cfg.save_to_path(&cfg_path).expect("save config");
    let loaded = AppConfig::load_from_path(&cfg_path).expect("load config");
    assert_eq!(loaded.capture.crop_size, cfg.capture.crop_size);
    assert!((loaded.capture.target_fps - 5.0).abs() < 0.05);

    assert!(
        parse_hotkey("Ctrl+Shift+F9")
            .expect("valid hotkey")
            .is_some()
    );
    assert!(parse_hotkey("").expect("empty hotkey").is_none());
    assert!(parse_hotkey("Ctrl+Shift").is_err());

    let parsed_meta = parse_onnx_metadata_names("{0: 'person', 1: 'bicycle', 2: 'car'}");
    assert_eq!(parsed_meta, vec!["person", "bicycle", "car"]);

    let lbl_file = dir.path().join("labels.yaml");
    fs::write(&lbl_file, "names:\n  0: cat\n  1: dog\n").expect("write yaml");
    assert_eq!(
        load_labels_file(&lbl_file).expect("yaml labels"),
        vec!["cat", "dog"]
    );

    // Verify letterbox preprocessing preserves aspect ratio and normalizes to [0, 1].
    let src = solid_rgb(100, 50, 255, 0, 128);
    let mut nchw = vec![0.0_f32; 3 * 64 * 64];
    let meta = preprocess_rgb24_nchw_f32(&src, 100, 50, 64, 64, ColorChannelOrder::Rgb, &mut nchw);
    assert!((meta.scale - 0.64).abs() < 1e-4);
    assert!(meta.pad_y > 0.0);

    // Latency percentile verification.
    let mut win = LatencyWindow::new(100);
    for ms in 1..=100 {
        win.push(Duration::from_millis(ms));
    }
    let summary = win.summary();
    assert!((summary.p50_ms - 50.0).abs() <= 1.5);
    assert!((summary.p95_ms - 95.0).abs() <= 1.5);
    assert!((summary.p99_ms - 99.0).abs() <= 1.5);

    // Dataset scanner ignores non-PNGs and counts PNGs cleanly.
    let scan_dir = dir.path().join("scan_test");
    fs::create_dir_all(&scan_dir).unwrap();
    write_solid_png(&scan_dir.join("a.png"), 32, 1, 2, 3);
    fs::write(scan_dir.join("b.jpg"), b"ignored").unwrap();
    let scanned = scan_png_dataset(&scan_dir, false).expect("scan");
    assert_eq!(scanned.png_files.len(), 1);
}

#[test]
fn batch_runner_pause_resume_cancel_and_pipeline_graceful_toggle() {
    use autocrop::capture::monitor::enumerate_monitors;
    use autocrop::config::StopFlushPolicy;
    use autocrop::filtering::batch::BatchFilterRunner;
    use autocrop::pipeline::CapturePipeline;
    use autocrop::telemetry::PipelineMetrics;
    use parking_lot::Mutex;

    // 1. Verify BatchFilterRunner lifecycle: scan -> start -> pause -> resume -> cancel/complete cleanly.
    let dir = TempDir::new().expect("tempdir");
    let model_path = dir.path().join("lifecycle.onnx");
    fs::write(&model_path, build_synthetic_detector_onnx(64, 64)).expect("write onnx");
    let ds = dir.path().join("ds");
    fs::create_dir_all(&ds).unwrap();
    for i in 0..40 {
        write_solid_png(&ds.join(format!("img_{i:03}.png")), 64, 240, 10, 10);
    }

    let mut runner = BatchFilterRunner::new();
    let (count, symlinks) = runner.scan_only(&ds, false).expect("scan_only");
    assert_eq!(count, 40);
    assert_eq!(symlinks, 0);

    runner
        .start(BatchFilterRequest {
            folder: ds.clone(),
            include_subfolders: false,
            dry_run: true,
            decode_workers: 2,
            ai_config: AiFilterConfig {
                enabled: true,
                model_path: Some(model_path),
                input_width: 64,
                input_height: 64,
                provider: ExecutionProviderChoice::Cpu,
                batch_size: 4,
                ..AiFilterConfig::default()
            },
            log_dir: dir.path().join("logs"),
        })
        .expect("start runner");

    runner.pause();
    runner.resume();
    runner.cancel();
    assert!(!runner.is_running());

    // 2. Repeated capture toggle & graceful shutdown (when a display monitor is attached).
    if let Ok(monitors) = enumerate_monitors()
        && let Some(primary) = monitors.into_iter().next()
    {
        let mut cfg = AppConfig::default();
        cfg.capture.output_dir = dir.path().join("captures");
        cfg.capture.crop_size = 64.min(primary.physical_width.min(primary.physical_height));
        cfg.capture.target_fps = 10.0;

        let metrics = Arc::new(PipelineMetrics::new(8));
        let preview = Arc::new(Mutex::new(None));

        for cycle in 0..2 {
            if let Ok(mut pipe) = CapturePipeline::start(
                &cfg,
                primary.clone(),
                Arc::clone(&metrics),
                Arc::clone(&preview),
            ) {
                std::thread::sleep(Duration::from_millis(120));
                let policy = if cycle == 0 {
                    StopFlushPolicy::DrainQueued
                } else {
                    StopFlushPolicy::DiscardQueued
                };
                pipe.stop(policy);
                assert!(!pipe.is_running());
            }
        }
    }
}

#[test]
fn global_hotkey_registration_and_dispatch() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use windows::Win32::Foundation::{LPARAM, WPARAM};
    use windows::Win32::UI::WindowsAndMessaging::{PostThreadMessageW, WM_HOTKEY};

    use autocrop::capture::hotkey::{GlobalHotkeyListener, HOTKEY_ID_CAPTURE};

    let cap_hits = Arc::new(AtomicUsize::new(0));
    let cap_c = Arc::clone(&cap_hits);

    let (listener, report) = GlobalHotkeyListener::start("Ctrl+Alt+F11", move || {
        cap_c.fetch_add(1, Ordering::SeqCst);
    })
    .expect("start hotkey listener");

    assert!(report.ok, "capture hotkey bind failed: {}", report.status);
    let mut listener = listener.expect("active listener");
    let tid = listener.thread_id();
    assert_ne!(tid, 0);

    unsafe {
        let _ = PostThreadMessageW(
            tid,
            WM_HOTKEY,
            WPARAM(HOTKEY_ID_CAPTURE as usize),
            LPARAM(0),
        );
    }

    std::thread::sleep(Duration::from_millis(80));
    assert_eq!(cap_hits.load(Ordering::SeqCst), 1);
    listener.stop();
}

#[test]
fn external_onnx_model_auto_reads_classes_and_filters_batch() {
    let Ok(model_env) = std::env::var("AUTOCROP_TEST_ONNX_MODEL") else {
        return;
    };
    let model_path = PathBuf::from(model_env);
    if !model_path.is_file() {
        return;
    }

    let ai_cfg = AiFilterConfig {
        enabled: true,
        realtime_enabled: true,
        model_path: Some(model_path),
        architecture: ModelArchitecture::Auto,
        provider: ExecutionProviderChoice::Auto,
        confidence_threshold: 0.50,
        iou_threshold: 0.45,
        min_object_count: 1,
        allowed_classes: vec![0],
        batch_size: 1,
        ..AiFilterConfig::default()
    };

    let mut engine = InferenceEngine::load(&ai_cfg).expect("load external ONNX model");
    assert!(!engine.info().labels.is_empty());
    let w = engine.info().input_width;
    let h = engine.info().input_height;
    assert!(w > 0 && h > 0);

    let blank = solid_rgb(w, h, 15, 15, 15);
    let _dets = engine
        .infer_single(&blank, w, h, 0.50, 0.45)
        .expect("infer with external ONNX model");

    let dir = TempDir::new().expect("tempdir");
    let ds = dir.path().join("ext_ds");
    fs::create_dir_all(&ds).unwrap();
    write_solid_png(&ds.join("empty_01.png"), w.min(h), 20, 20, 20);
    write_solid_png(&ds.join("empty_02.png"), w.min(h), 30, 30, 30);

    let snap = run_batch_filtering_blocking(BatchFilterRequest {
        folder: ds,
        include_subfolders: false,
        dry_run: true,
        decode_workers: 2,
        ai_config: ai_cfg,
        log_dir: dir.path().join("logs"),
    })
    .expect("batch filter with external ONNX model");

    assert_eq!(snap.state, BatchRunState::Completed);
    assert_eq!(snap.total_images, 2);
    assert_eq!(snap.processing_errors, 0);
}

#[test]
fn live_preview_stream_captures_real_monitor_frame() {
    use autocrop::capture::monitor::enumerate_monitors;
    use autocrop::pipeline::LivePreviewStream;
    use parking_lot::Mutex;

    let Ok(monitors) = enumerate_monitors() else {
        return;
    };
    let Some(primary) = monitors.into_iter().next() else {
        return;
    };

    let mut cfg = AppConfig::default();
    cfg.capture.crop_size = 320.min(primary.physical_width.min(primary.physical_height));
    let preview = Arc::new(Mutex::new(None));

    let mut stream = LivePreviewStream::start(&cfg, primary, Arc::clone(&preview))
        .expect("start LivePreviewStream");

    let mut got_frame = false;
    for _ in 0..30 {
        std::thread::sleep(Duration::from_millis(50));
        if let Some(snap) = preview.lock().clone() {
            assert_eq!(snap.width, cfg.capture.crop_size);
            assert_eq!(snap.height, cfg.capture.crop_size);
            assert_eq!(
                snap.rgb24.len(),
                (cfg.capture.crop_size * cfg.capture.crop_size * 3) as usize
            );
            assert!(snap.frame_seq >= 1);
            println!(
                "LivePreviewStream captured real frame seq={} ({}x{})",
                snap.frame_seq, snap.width, snap.height
            );
            got_frame = true;
            break;
        }
    }
    stream.stop();
    assert!(
        got_frame,
        "LivePreviewStream should deliver at least one live cropped frame within 1.5s"
    );
}

#[test]
fn negative_retention_percentage_cap() {
    // 1. Pure math helpers for negative retention percentage.
    assert_eq!(max_negatives_to_keep(90, 500, 0.0), 0);
    assert_eq!(max_negatives_to_keep(90, 500, 10.0), 10);
    assert_eq!(max_negatives_to_keep(8, 50, 20.0), 2);
    assert_eq!(max_negatives_to_keep(8, 50, 10.0), 0);
    assert_eq!(max_negatives_to_keep(0, 50, 10.0), 0);
    assert_eq!(max_negatives_to_keep(0, 50, 100.0), 50);
    assert_eq!(max_negatives_to_keep(100, 4, 50.0), 4);

    assert!(!should_keep_negative_realtime(10, 0, 0.0));
    assert!(should_keep_negative_realtime(9, 0, 10.0));
    assert!(!should_keep_negative_realtime(8, 0, 10.0));
    assert!(should_keep_negative_realtime(0, 0, 100.0));

    let mask = select_uniform_keep_mask(12, 2);
    assert_eq!(mask.iter().filter(|&&b| b).count(), 2);

    // 2. Real-time streaming retention caps negative frames at <= 20%.
    let dir = TempDir::new().expect("tempdir");
    let model_path = dir.path().join("neg_cap.onnx");
    fs::write(&model_path, build_synthetic_detector_onnx(64, 64)).expect("write onnx");

    let mut ai_cfg = AiFilterConfig {
        enabled: true,
        realtime_enabled: true,
        model_path: Some(model_path),
        input_width: 64,
        input_height: 64,
        confidence_threshold: 0.50,
        iou_threshold: 0.45,
        min_object_count: 1,
        allowed_classes: vec![],
        max_negative_percent: 20.0,
        provider: ExecutionProviderChoice::Cpu,
        batch_size: 4,
        ..AiFilterConfig::default()
    };

    let mut rt = RealtimeFilter::from_config(&ai_cfg).expect("realtime filter");
    let red_rgb = solid_rgb(64, 64, 240, 10, 10);
    let dark_rgb = solid_rgb(64, 64, 10, 10, 10);

    // Negative before any positive is discarded because 1/1 = 100% > 20%.
    let (s0, _) = rt.evaluate_frame(&dark_rgb, 64, 64);
    assert_eq!(rt.decide_retention(&s0), RealtimeRetention::DiscardNegative);

    // 4 positives -> 1 negative allowed (1/5 = 20%), next negative discarded (2/6 = 33%).
    for _ in 0..4 {
        let (s, _) = rt.evaluate_frame(&red_rgb, 64, 64);
        assert_eq!(rt.decide_retention(&s), RealtimeRetention::SavePositive);
    }
    let (s_neg1, _) = rt.evaluate_frame(&dark_rgb, 64, 64);
    assert_eq!(
        rt.decide_retention(&s_neg1),
        RealtimeRetention::SaveNegativeQuota
    );
    let (s_neg2, _) = rt.evaluate_frame(&dark_rgb, 64, 64);
    assert_eq!(
        rt.decide_retention(&s_neg2),
        RealtimeRetention::DiscardNegative
    );
    assert_eq!(rt.kept_counts(), (4, 1));

    // 3. Batch mode with 20% negative cap: 12 negatives sorted BEFORE 8 positives ->
    // keeps all 8 positives + 2 uniformly sampled negatives (2/10 = 20%), deletes 10 negatives.
    let ds = dir.path().join("batch_neg_cap");
    fs::create_dir_all(&ds).expect("mkdir");
    let mut neg_paths = Vec::new();
    for i in 0..12 {
        let p = ds.join(format!("00_neg_{i:02}.png"));
        write_solid_png(&p, 64, 5, 5, 5);
        neg_paths.push(p);
    }
    let mut pos_paths = Vec::new();
    for i in 0..8 {
        let p = ds.join(format!("01_pos_{i:02}.png"));
        write_solid_png(&p, 64, 245, 5, 5);
        pos_paths.push(p);
    }

    let dry = run_batch_filtering_blocking(BatchFilterRequest {
        folder: ds.clone(),
        include_subfolders: false,
        dry_run: true,
        decode_workers: 2,
        ai_config: ai_cfg.clone(),
        log_dir: dir.path().join("logs_dry"),
    })
    .expect("dry run with negative cap");
    assert_eq!(dry.state, BatchRunState::Completed);
    assert_eq!(dry.valid_images, 8);
    assert_eq!(dry.invalid_images, 12);
    assert_eq!(dry.kept_negative_images, 2);
    assert_eq!(dry.deleted_images, 0);
    assert!(neg_paths.iter().all(|p| p.exists()));

    let del = run_batch_filtering_blocking(BatchFilterRequest {
        folder: ds.clone(),
        include_subfolders: false,
        dry_run: false,
        decode_workers: 2,
        ai_config: ai_cfg.clone(),
        log_dir: dir.path().join("logs_del"),
    })
    .expect("delete run with negative cap");
    assert_eq!(del.state, BatchRunState::Completed);
    assert_eq!(del.valid_images, 8);
    assert_eq!(del.invalid_images, 12);
    assert_eq!(del.kept_negative_images, 2);
    assert_eq!(del.deleted_images, 10);
    assert!(pos_paths.iter().all(|p| p.exists()));
    let remaining_negs = neg_paths.iter().filter(|p| p.exists()).count();
    assert_eq!(remaining_negs, 2);

    // 4. Config TOML persistence round-trip for the negative cap.
    ai_cfg.max_negative_percent = 12.5;
    let full_cfg = AppConfig {
        ai: ai_cfg,
        ..AppConfig::default()
    };
    let cfg_path = dir.path().join("roundtrip.toml");
    full_cfg.save_to_path(&cfg_path).expect("save config");
    let loaded = AppConfig::load_from_path(&cfg_path).expect("load config");
    assert!((loaded.ai.max_negative_percent - 12.5).abs() < 1e-4);
}

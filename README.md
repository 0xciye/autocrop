# AutoCrop: Windows High-Performance Screen Capture & AI Dataset Collector

AutoCrop is a native Windows desktop application written in Rust for high-throughput, lossless center-cropped screen capture and local AI object-detection dataset curation. It runs completely offline with zero Python, Electron, or external API dependencies.

## Two Desktop Editions

Building the workspace produces two native Windows x64 executables sharing the same GPU capture engine:

1. **`autocrop-capture.exe` (Capture-Only Edition):** Compact `780 x 540` two-tab app (`Capture`, `Settings`) with zero AI runtime overhead. Uses exclusively Windows Graphics Capture (Direct3D 11) with live in-app Crop Preview, crop presets (`224..1024`, `Custom`), synced FPS/Interval controls, global hotkey (`F9`), and lossless PNG saving.
2. **`autocrop.exe` (Full Capture + AI Filter Edition):** Compact `860 x 590` three-tab app (`Capture`, unified `AI Filter`, `Settings`) adding automatic ONNX model class reading with clickable class toggle chips (no manual class ID entry), Real-Time Mode A filtering, and Batch Dataset Mode B filtering (Dry Run & Safe Permanent Delete).

## Key Capabilities

- **Windows Graphics Capture (WGC + Direct3D 11 Only)**: Single modern Windows 10 (1903+) / Windows 11 capture backend (`Direct3D11CaptureFramePool::CreateFreeThreaded`) with live in-app Crop Preview (no floating overlay on your screen). Crops `CropSize x CropSize` physical pixels directly on the GPU (`CopySubresourceRegion` for SDR, HLSL compute shader with Reinhard tone-mapping for HDR) into a persistent staging texture without copying the full monitor framebuffer to CPU.
- **Exact Physical-Pixel Center Crop**: Applies `x = floor((ScreenWidth - CropSize) / 2)`, `y = floor((ScreenHeight - CropSize) / 2)` with per-monitor DPI awareness (`DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`), presets (`224`, `320`, `416`, `512`, `640`, `768`, `1024`, `Custom`), strict bounds validation, and zero post-crop resizing.
- **Lossless PNG Async Pipeline**: Bounded channels with controlled frame-drop backpressure, pooled frame buffers, XXH3-64 duplicate-frame skipping, multi-worker lossless PNG encoding (Native Rust `png`/`fdeflate` or Windows Imaging Component `WIC`), atomic non-overwriting file writes (`capture_YYYYMMDD_HHMMSS_NNN.png`), minimum free disk space protection, and configurable global hotkeys.
- **Local AI Object Detection Filter (ONNX Runtime)**: Supports user-supplied `.onnx` models (`YOLOv5`, `YOLOv8`, `YOLOv10`, `YOLO11`, and generic Post-NMS detection models) with automatic hardware Execution Provider detection (`DirectML`, `CUDA`, `TensorRT`, `OpenVINO`, `CPU` fallback), FP32/FP16 support, letterbox preprocessing, class-aware NMS, and ONNX metadata label extraction.
  - **Mode A (Real-Time Filtering)**: Runs inference in the capture pipeline before PNG encoding, discarding invalid frames without touching disk.
  - **Mode B (Batch Folder Filtering)**: Scans an existing PNG dataset folder (non-recursive by default, refusing symlinks/junctions outside root scope), decodes in parallel with bounded memory, runs batched inference, supports Dry Run and Permanent Delete (after explicit confirmation), preserves valid images untouched, never deletes files on decode/inference errors, and writes a JSONL deletion audit log.
- **Native Windows 11 Desktop UI (Slint)**: Dark and Light themes meeting WCAG AA contrast, full keyboard navigation with visible focus indicators, throttled live crop preview with detection boxes, and real-time hardware telemetry (`N/A` reported whenever a metric is unavailable).

## Compatibility Matrix

| Component | Supported Targets | Notes |
|---|---|---|
| Operating System | Windows 11 x64 (Primary), Windows 10 x64 (1903+) | Uses Windows Graphics Capture (WGC + Direct3D 11) exclusively |
| GPU Capture & Crop | NVIDIA, AMD, Intel (Direct3D 11.0 / 11.1) | Supports SDR (`BGRA8`/`RGBA8`) and HDR (`RGBA16F`/`R10G10B10A2`) |
| AI Runtime | ONNX Runtime >= 1.17 (`api-17`, dynamic load) | Uses built-in `C:\Windows\System32\onnxruntime.dll` on Windows 11 or custom DLL next to `autocrop.exe` |
| AI Execution Providers | DirectML (AMD/NVIDIA/Intel), CUDA, TensorRT, OpenVINO, CPU | Safe automatic fallback to CPU if an EP is unavailable |
| Privileges | Standard User (No Administrator required) | Respects Windows display capture protections |

## Measured Hardware Benchmarks

All metrics below were measured locally using `target\release\autocrop-bench.exe` on:
- **GPU**: AMD Radeon RX 6600 (8,146 MB VRAM)
- **Runtime**: Windows 11 `C:\Windows\System32\onnxruntime.dll` (DirectML + CPU available)

### 1. Direct3D 11 GPU Center Crop (`1920x1080 BGRA -> CropSize x CropSize RGB24`)

| Crop Size | Avg Latency | P50 | P95 | P99 | Max Sustainable FPS | Process RAM |
|---|---:|---:|---:|---:|---:|---:|
| `320 x 320` | 0.212 ms | 0.208 ms | 0.260 ms | 0.319 ms | 4,694.4 FPS | 67.9 MB |
| `640 x 640` | 0.560 ms | 0.544 ms | 0.680 ms | 0.767 ms | 1,782.0 FPS | 73.5 MB |
| `1024 x 1024` | 1.160 ms | 1.125 ms | 1.347 ms | 1.621 ms | 861.2 FPS | 84.9 MB |

### 2. Lossless PNG Encoder Comparison (Native Rust `png`/`fdeflate` vs. Windows WIC)

| Crop Size | Encoder Backend | Avg Latency | P50 | P95 | P99 | Throughput | Output Size |
|---|---|---:|---:|---:|---:|---:|---:|
| `320 x 320` | Native UltraFast (`fdeflate`) | 0.40 ms | 0.40 ms | 0.52 ms | 0.69 ms | 2,524.9 img/s | 146.8 KB |
| `320 x 320` | Native Balanced | 1.10 ms | 1.03 ms | 1.53 ms | 1.74 ms | 908.5 img/s | 3.3 KB |
| `320 x 320` | Windows WIC PNG | 1.21 ms | 1.10 ms | 1.59 ms | 3.82 ms | 824.4 img/s | 2.8 KB |
| `640 x 640` | Native UltraFast (`fdeflate`) | 1.64 ms | 1.57 ms | 1.98 ms | 2.54 ms | 610.4 img/s | 586.4 KB |
| `640 x 640` | Native Balanced | 3.69 ms | 3.51 ms | 4.50 ms | 5.27 ms | 270.9 img/s | 10.1 KB |
| `640 x 640` | Windows WIC PNG | 4.24 ms | 3.95 ms | 5.24 ms | 5.90 ms | 236.1 img/s | 7.6 KB |
| `1024 x 1024` | Native UltraFast (`fdeflate`) | 4.63 ms | 4.59 ms | 5.57 ms | 5.82 ms | 215.8 img/s | 1,500.5 KB |
| `1024 x 1024` | Native Balanced | 9.16 ms | 9.16 ms | 10.34 ms | 10.45 ms | 109.2 img/s | 23.3 KB |
| `1024 x 1024` | Windows WIC PNG | 9.89 ms | 9.80 ms | 10.72 ms | 11.02 ms | 101.1 img/s | 16.0 KB |

**Conclusion from measurements:** Native Rust `png` with `fdeflate` (`UltraFast`) is **2.1x to 3.0x faster** than Windows Imaging Component (WIC) across all tested crop sizes, making it the optimal default for 30-60 FPS capture. `Native Balanced` or `WIC` are available in Settings when minimizing disk usage matters more than peak frame rate.

### 3. Capture Pipeline Target Simulation (`640x640`, Native UltraFast PNG + Atomic Disk Write)

| AI Filter | Target FPS | Measured FPS | Dropped | Avg Latency | P95 | P99 | Process RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| OFF | 10 FPS | 10.5 FPS | 0.0% | 2.78 ms | 3.46 ms | 4.51 ms | 57.5 MB |
| OFF | 30 FPS | 30.5 FPS | 0.0% | 2.56 ms | 3.29 ms | 3.59 ms | 57.5 MB |
| OFF | 60 FPS | 60.4 FPS | 0.0% | 2.38 ms | 3.09 ms | 3.98 ms | 40.3 MB |
| ON (DirectML) | 10 FPS | 10.5 FPS | 0.0% | 4.64 ms | 5.98 ms | 7.26 ms | 105.7 MB |
| ON (DirectML) | 30 FPS | 30.5 FPS | 0.0% | 3.67 ms | 5.23 ms | 5.25 ms | 105.7 MB |
| ON (DirectML) | 60 FPS | 60.4 FPS | 0.0% | 4.46 ms | 5.81 ms | 17.34 ms | 105.8 MB |

*(Note: AI ON timings above use the lightweight synthetic ONNX detector; real-world FPS with heavier YOLO models depends on model size and GPU compute throughput.)*

### 4. Batch Dataset Filtering (`320x320` PNG, Parallel Decode + Batched DirectML Inference, Batch 16)

| Dataset Size | Total Time | Throughput | Valid / Invalid / Errors | Execution Provider | Peak Process RAM |
|---:|---:|---:|---|---|---:|
| 1,000 images | 0.74 s | 1,348.0 img/s | 500 / 500 / 0 | DirectML (GPU #0) | 67.4 MB |
| 10,000 images | 6.43 s | 1,556.1 img/s | 5,000 / 5,000 / 0 | DirectML (GPU #0) | 66.1 MB |

Run `.\target\release\autocrop-bench.exe --100k` to also run the 100,000-image benchmark on your target drive.

## Architecture Overview

```text
src/
├── main.rs                 # DPI-aware Full Edition entrypoint (`autocrop.exe`)
├── lib.rs                  # Public library crate exports
├── app/mod.rs              # Slint UI controller, timers, hotkeys, and state sync
├── capture/
│   ├── mod.rs              # Unified WGC capture session handle
│   ├── wgc.rs              # Windows Graphics Capture (free-threaded D3D11 frame pool)
│   ├── monitor.rs          # Per-monitor physical pixel & DPI enumeration
│   └── hotkey.rs           # Win32 RegisterHotKey listener thread
├── graphics/
│   ├── device.rs           # DXGI adapter discovery, multithread-safe D3D11 device & WinRT interop
│   ├── crop.rs             # Exact physical-pixel center-crop math & validation
│   └── texture.rs          # GPU subresource SDR crop, HLSL HDR tone-map crop, and frame pool
├── storage/
│   ├── png_encoder.rs      # Native Rust PNG (fdeflate/miniz) + Windows WIC encoder & decoder
│   ├── writer.rs           # Atomic unique-filename disk writer + disk space guard
│   └── deletion.rs         # Canonical-root safe permanent deletion + JSONL audit log
├── inference/
│   ├── provider.rs         # Dynamic ONNX Runtime discovery & EP probe/fallback plan
│   ├── preprocess.rs       # Zero-allocation letterbox NCHW preprocessing (FP32 / FP16)
│   ├── postprocess.rs      # Coordinate un-letterboxing, IoU, and class-aware NMS
│   ├── adapters/mod.rs     # YOLOv5, YOLOv8/YOLO11, YOLOv10, and Post-NMS adapters
│   ├── model.rs            # Labels loader (.txt/.json/.yaml) & ONNX metadata parser
│   ├── runtime.rs          # Reusable ONNX session, warm-up, and batched inference
│   └── test_model.rs       # Pure-Rust minimal ONNX detector generator for tests/benchmarks
├── filtering/
│   ├── validation.rs       # 3-state validation (Valid / Invalid / ProcessingError)
│   ├── realtime.rs         # Mode A real-time single-frame filter
│   └── batch.rs            # Mode B parallel-decode batched folder filter (pause/resume/cancel)
├── pipeline/mod.rs         # Bounded async Capture -> AI -> Encode Pool -> Disk Writer & LivePreviewStream
├── telemetry/mod.rs        # FPS, P50/P95/P99 latency windows, CPU/RAM, DXGI VRAM, PDH GPU
├── config/mod.rs           # TOML config persistence (portable folder when portable.flag exists, else %APPDATA%\autocrop)
├── ui/
│   ├── mod.rs              # Slint module glue and live preview box rasterizer
│   └── file_dialog.rs      # Native Win32 COM IFileOpenDialog folder & file pickers
├── error/mod.rs            # Typed application errors
└── bin/
    ├── capture_only.rs     # Capture-Only Edition entrypoint (`autocrop-capture.exe`)
    └── benchmark.rs        # Hardware benchmark & ONNX inspector (`autocrop-bench.exe`)
assets/
├── autocrop.ico            # Multi-resolution Windows icon (16..256 px) embedded in both executables
├── autocrop.png            # 256x256 icon embedded in Slint window & header
└── app.rc                  # Win32 resource script (icon + version info)
ui/
├── theme.slint             # Dark/Light design tokens and keyboard-accessible controls
└── app.slint               # Capture, unified AI Filter, Settings pages & delete modal
```

## Build From Source

### Prerequisites

- Windows 10 (1903+) or Windows 11 x64
- Rust stable toolchain (`x86_64-pc-windows-msvc`, Rust 1.92+)
- Visual Studio Build Tools (MSVC C++ linker & Windows 10/11 SDK)

### Build, Test, and Lint

```powershell
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release
```

### Run

```powershell
# Launch Capture-Only Edition (Capture + Settings)
.\target\release\autocrop-capture.exe

# Launch Full Edition (Capture + AI Filter + Settings)
.\target\release\autocrop.exe

# Inspect any ONNX model (tensors, embedded classes, DirectML vs CPU latency)
.\target\release\autocrop-bench.exe --inspect path\to\model.onnx

# Run hardware benchmark (add --100k for the 100,000-image dataset benchmark)
.\target\release\autocrop-bench.exe
```

## Portable Distribution & Execution Provider DLLs

Both release executables (`autocrop-capture.exe` and `autocrop.exe`, each ~9.28 MB) are statically linked against the MSVC C runtime (`+crt-static` in `.cargo/config.toml`), embed a custom multi-resolution Windows icon, and import only standard Windows 10 (1903+) / Windows 11 system DLLs (zero `VCRUNTIME140.dll`, `MSVCP140.dll`, installer, or Python dependency).

Ready-to-copy portable folders are packaged in `dist/`:
- `dist\AutoCrop-Capture-Portable\` (`autocrop-capture.exe` + `portable.flag` + `README.txt`)
- `dist\AutoCrop-Full-Portable\` (`autocrop.exe` + `portable.flag` + `README.txt`)

When `portable.flag` is present beside the executable, `config.toml`, `captures/`, and filter audit logs are stored inside that folder instead of `%APPDATA%`.

- **Windows 11**: Automatically discovers `C:\Windows\System32\onnxruntime.dll` (supporting DirectML + CPU out of the box).
- **Windows 10 / Custom CUDA, TensorRT, OpenVINO, DirectML builds**: Place the matching `onnxruntime.dll` (and provider DLLs such as `onnxruntime_providers_cuda.dll` or `DirectML.dll`) in the same folder as `autocrop.exe`, or select the DLL path on the **Settings** page.

## Licensing

AutoCrop is licensed under the MIT License (see `LICENSE`). Third-party crate and runtime licenses are documented in `THIRD_PARTY_LICENSES.md`.

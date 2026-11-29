# Third-Party Dependency Licenses

AutoCrop is distributed under the MIT License (see `LICENSE`). Below are the direct third-party crates and runtime components used by this project, together with their respective licenses (exact locked versions are recorded in `Cargo.lock`).

| Dependency | Purpose | License |
|---|---|---|
| `windows` (Microsoft `windows-rs`) | Win32, Direct3D 11, DXGI, WIC, WinRT Windows Graphics Capture, HiDPI, PDH | MIT OR Apache-2.0 |
| `slint` / `slint-build` | Native Rust desktop GUI toolkit | GPL-3.0-only OR LicenseRef-Slint-Royalty-free-2.0 OR LicenseRef-Slint-Commercial |
| `ort` (pykeio) | Rust bindings for Microsoft ONNX Runtime (`load-dynamic`) | MIT OR Apache-2.0 |
| `ONNX Runtime` (`onnxruntime.dll`) | Local AI inference runtime (loaded dynamically at runtime) | MIT (Microsoft Corporation) |
| `half` | IEEE 754 FP16 (`f16`) tensor conversion | MIT OR Apache-2.0 |
| `png` (`fdeflate`, `miniz_oxide`) | Native lossless PNG encoder and decoder | MIT OR Apache-2.0 |
| `crossbeam-channel` | Bounded multi-producer/multi-consumer lock-free channels | MIT OR Apache-2.0 |
| `rayon` | Bounded parallel thread pools for batch image decoding | MIT OR Apache-2.0 |
| `parking_lot` | High-performance synchronization primitives | MIT OR Apache-2.0 |
| `serde` / `serde_json` / `toml` | Configuration persistence and audit log serialization | MIT OR Apache-2.0 |
| `thiserror` | Structured error types | MIT OR Apache-2.0 |
| `tracing` / `tracing-subscriber` | Structured diagnostics and logging | MIT |
| `chrono` | Local timestamps for capture filenames and audit logs | MIT OR Apache-2.0 |
| `xxhash-rust` | XXH3-64 fast duplicate-frame hashing | BSL-1.0 |
| `sysinfo` | Real CPU and memory telemetry | MIT |
| `directories` | Standard Windows `%APPDATA%` configuration directories | MIT OR Apache-2.0 |
| `tempfile` (dev-only) | Isolated temporary directories for integration tests | MIT OR Apache-2.0 |

## Note on Slint Licensing

Slint is dual-licensed under GPL-3.0, the Slint Royalty-Free Desktop/Mobile License 2.0 (which permits proprietary desktop distribution with attribution), and a Commercial License. Refer to `https://slint.dev/licensing` before commercial redistribution.

use std::fs;
use std::path::{Component, Path, PathBuf};

use directories::ProjectDirs;
use serde::{Deserialize, Serialize};

use crate::error::{AppError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ThemeMode {
    #[default]
    Dark,
    Light,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PngCompressionLevel {
    Uncompressed,
    #[default]
    UltraFast,
    Fast,
    Balanced,
    High,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PngEncoderBackend {
    #[default]
    NativePng,
    WindowsImagingComponent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StopFlushPolicy {
    #[default]
    DrainQueued,
    DiscardQueued,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionProviderChoice {
    #[default]
    Auto,
    DirectMl,
    Cuda,
    TensorRt,
    OpenVino,
    Cpu,
}

impl ExecutionProviderChoice {
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Auto => "Auto (Best Available)",
            Self::DirectMl => "DirectML (Windows GPU)",
            Self::Cuda => "CUDA (NVIDIA GPU)",
            Self::TensorRt => "TensorRT (NVIDIA GPU)",
            Self::OpenVino => "OpenVINO (Intel CPU/GPU/NPU)",
            Self::Cpu => "CPU",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModelArchitecture {
    #[default]
    Auto,
    YoloV8,
    YoloV5,
    YoloV10,
    Yolo11,
    GenericPostNms,
}

impl ModelArchitecture {
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Auto => "Auto Detect",
            Self::YoloV8 => "YOLOv8",
            Self::YoloV5 => "YOLOv5",
            Self::YoloV10 => "YOLOv10 (NMS-Free)",
            Self::Yolo11 => "YOLO11",
            Self::GenericPostNms => "Generic Post-NMS (xyxy, score, class)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ColorChannelOrder {
    #[default]
    Rgb,
    Bgr,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CaptureConfig {
    pub monitor_id: Option<String>,
    pub crop_size: u32,
    pub target_fps: f64,
    pub capture_interval_ms: f64,
    pub output_dir: PathBuf,
    pub png_compression: PngCompressionLevel,
    pub png_encoder_backend: PngEncoderBackend,
    pub include_cursor: bool,
    pub skip_duplicate_frames: bool,
    pub max_saved_images: u64,
    pub min_free_disk_mb: u64,
    pub stop_flush_policy: StopFlushPolicy,
    pub preview_max_fps: u32,
}

impl Default for CaptureConfig {
    fn default() -> Self {
        let default_output = if let Some(portable_dir) = portable_root_dir() {
            portable_dir.join("captures")
        } else {
            directories::UserDirs::new()
                .and_then(|u| u.picture_dir().map(|p| p.join("AutoCropDataset")))
                .unwrap_or_else(|| PathBuf::from("captures"))
        };
        Self {
            monitor_id: None,
            crop_size: 640,
            target_fps: 10.0,
            capture_interval_ms: 100.0,
            output_dir: default_output,
            png_compression: PngCompressionLevel::UltraFast,
            png_encoder_backend: PngEncoderBackend::NativePng,
            include_cursor: false,
            skip_duplicate_frames: true,
            max_saved_images: 0,
            min_free_disk_mb: 2048,
            stop_flush_policy: StopFlushPolicy::DrainQueued,
            preview_max_fps: 15,
        }
    }
}

impl CaptureConfig {
    pub fn set_fps(&mut self, fps: f64) {
        let clamped = fps.clamp(0.1, 240.0);
        self.target_fps = clamped;
        self.capture_interval_ms = (1000.0 / clamped * 100.0).round() / 100.0;
    }

    pub fn set_interval_ms(&mut self, interval_ms: f64) {
        let clamped = interval_ms.clamp(4.16, 10_000.0);
        self.capture_interval_ms = clamped;
        self.target_fps = (1000.0 / clamped * 100.0).round() / 100.0;
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AiFilterConfig {
    pub enabled: bool,
    pub realtime_enabled: bool,
    pub model_path: Option<PathBuf>,
    pub labels_path: Option<PathBuf>,
    pub onnxruntime_dll_path: Option<PathBuf>,
    pub architecture: ModelArchitecture,
    pub input_width: u32,
    pub input_height: u32,
    pub color_order: ColorChannelOrder,
    pub confidence_threshold: f32,
    pub iou_threshold: f32,
    pub min_object_count: usize,
    pub allowed_classes: Vec<usize>,
    pub max_negative_percent: f32,
    pub provider: ExecutionProviderChoice,
    pub gpu_device_id: i32,
    pub batch_size: usize,
    pub prefer_fp16: bool,
    pub intra_op_threads: usize,
}

impl Default for AiFilterConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            realtime_enabled: false,
            model_path: None,
            labels_path: None,
            onnxruntime_dll_path: None,
            architecture: ModelArchitecture::Auto,
            input_width: 640,
            input_height: 640,
            color_order: ColorChannelOrder::Rgb,
            confidence_threshold: 0.50,
            iou_threshold: 0.45,
            min_object_count: 1,
            allowed_classes: Vec::new(),
            max_negative_percent: 0.0,
            provider: ExecutionProviderChoice::Auto,
            gpu_device_id: 0,
            batch_size: 8,
            prefer_fp16: false,
            intra_op_threads: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BatchFilterConfig {
    pub folder_path: Option<PathBuf>,
    pub include_subfolders: bool,
    pub dry_run: bool,
    pub decode_workers: usize,
}

impl Default for BatchFilterConfig {
    fn default() -> Self {
        Self {
            folder_path: None,
            include_subfolders: false,
            dry_run: true,
            decode_workers: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PerformanceConfig {
    pub frame_queue_size: usize,
    pub encoder_workers: usize,
    pub preferred_gpu_index: usize,
}

impl Default for PerformanceConfig {
    fn default() -> Self {
        Self {
            frame_queue_size: 16,
            encoder_workers: 0,
            preferred_gpu_index: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub theme: ThemeMode,
    pub global_hotkey: String,
    pub capture: CaptureConfig,
    pub ai: AiFilterConfig,
    pub batch: BatchFilterConfig,
    pub performance: PerformanceConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            theme: ThemeMode::Dark,
            global_hotkey: "F9".to_string(),
            capture: CaptureConfig::default(),
            ai: AiFilterConfig::default(),
            batch: BatchFilterConfig::default(),
            performance: PerformanceConfig::default(),
        }
    }
}

/// Returns the executable directory when running in portable mode (`portable.flag` or `config.toml` present).
pub fn portable_root_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    if dir.join("portable.flag").is_file() || dir.join("config.toml").is_file() {
        Some(dir.to_path_buf())
    } else {
        None
    }
}

fn portable_config_root(path: &Path) -> Option<PathBuf> {
    portable_root_dir().filter(|root| path == root.join("config.toml"))
}

impl AppConfig {
    pub fn default_config_path() -> PathBuf {
        if let Some(portable_dir) = portable_root_dir() {
            return portable_dir.join("config.toml");
        }
        if let Some(proj) = ProjectDirs::from("io", "autocrop", "AutoCrop") {
            proj.config_dir().join("config.toml")
        } else {
            PathBuf::from("autocrop.toml")
        }
    }

    pub fn load_from_path(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = fs::read_to_string(path).map_err(|e| AppError::Config(e.to_string()))?;
        let mut cfg: Self = toml::from_str(&text).map_err(|e| AppError::Config(e.to_string()))?;
        if let Some(root) = portable_config_root(path) {
            for value in cfg.local_paths() {
                if !value.has_root()
                    && !matches!(value.components().next(), Some(Component::Prefix(_)))
                {
                    *value = root.join(&*value);
                }
            }
        }
        cfg.sanitize();
        Ok(cfg)
    }

    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| AppError::Config(e.to_string()))?;
        }
        let mut config = self.clone();
        if let Some(root) = portable_config_root(path) {
            for value in config.local_paths() {
                if let Ok(relative) = value.strip_prefix(&root)
                    && !relative
                        .components()
                        .any(|part| part == Component::ParentDir)
                {
                    *value = if relative.as_os_str().is_empty() {
                        PathBuf::from(".")
                    } else {
                        relative.to_path_buf()
                    };
                }
            }
        }
        let text = toml::to_string_pretty(&config).map_err(|e| AppError::Config(e.to_string()))?;
        let tmp = path.with_extension("toml.tmp");
        fs::write(&tmp, text).map_err(|e| AppError::Config(e.to_string()))?;
        fs::rename(&tmp, path).map_err(|e| AppError::Config(e.to_string()))?;
        Ok(())
    }

    fn local_paths(&mut self) -> impl Iterator<Item = &mut PathBuf> {
        [
            Some(&mut self.capture.output_dir),
            self.ai.model_path.as_mut(),
            self.ai.labels_path.as_mut(),
            self.ai.onnxruntime_dll_path.as_mut(),
            self.batch.folder_path.as_mut(),
        ]
        .into_iter()
        .flatten()
    }

    pub fn sanitize(&mut self) {
        self.capture.crop_size = self.capture.crop_size.max(16);
        self.capture.set_fps(self.capture.target_fps);
        self.capture.preview_max_fps = self.capture.preview_max_fps.clamp(1, 30);
        self.ai.confidence_threshold = self.ai.confidence_threshold.clamp(0.01, 0.99);
        self.ai.iou_threshold = self.ai.iou_threshold.clamp(0.01, 0.99);
        self.ai.min_object_count = self.ai.min_object_count.max(1);
        self.ai.max_negative_percent = if self.ai.max_negative_percent.is_finite() {
            self.ai.max_negative_percent.clamp(0.0, 100.0)
        } else {
            0.0
        };
        self.ai.batch_size = self.ai.batch_size.clamp(1, 64);
        self.performance.frame_queue_size = self.performance.frame_queue_size.clamp(2, 128);
    }
}

use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AppError {
    #[error(
        "Invalid crop size {crop_size}px for monitor resolution {screen_width}x{screen_height}px (must be between {min_size}px and {max_size}px)"
    )]
    InvalidCropSize {
        crop_size: u32,
        screen_width: u32,
        screen_height: u32,
        min_size: u32,
        max_size: u32,
    },

    #[error("Monitor not found: {0}")]
    MonitorNotFound(String),

    #[error("Screen capture error: {0}")]
    Capture(String),

    #[error("Direct3D 11 device lost or reset: {0}")]
    DeviceLost(String),

    #[error("Graphics processing error: {0}")]
    Graphics(String),

    #[error("PNG encoding error: {0}")]
    PngEncode(String),

    #[error("PNG decoding error for {path}: {message}")]
    PngDecode { path: PathBuf, message: String },

    #[error(
        "Insufficient disk space on {path}: {available_mb} MB available, minimum required is {required_mb} MB"
    )]
    InsufficientDiskSpace {
        path: PathBuf,
        available_mb: u64,
        required_mb: u64,
    },

    #[error("Storage I/O error at {path}: {source}")]
    StorageIo {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("Path safety violation: {0}")]
    UnsafePath(String),

    #[error("ONNX Runtime unavailable: {0}")]
    RuntimeUnavailable(String),

    #[error("Model load error for {path}: {message}")]
    ModelLoad { path: PathBuf, message: String },

    #[error("Incompatible model: {0}")]
    IncompatibleModel(String),

    #[error("Inference execution error: {0}")]
    Inference(String),

    #[error("Configuration error: {0}")]
    Config(String),

    #[error("Hotkey registration error: {0}")]
    Hotkey(String),

    #[error("Windows API error: {0}")]
    Windows(#[from] windows::core::Error),
}

pub type Result<T> = std::result::Result<T, AppError>;

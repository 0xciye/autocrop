pub mod hotkey;
pub mod monitor;
pub mod wgc;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::Sender;

use crate::capture::monitor::MonitorInfo;
use crate::error::{AppError, Result};
use crate::graphics::texture::{FrameBufferPool, PooledFrameBuffer};

pub struct CaptureFrame {
    pub rgb24: PooledFrameBuffer,
    pub width: u32,
    pub height: u32,
    pub captured_at: Instant,
    pub capture_duration: Duration,
    pub crop_duration: Duration,
}

#[derive(Debug, Clone)]
pub struct CaptureOptions {
    pub monitor: MonitorInfo,
    pub crop_size: u32,
    pub target_fps: f64,
    pub include_cursor: bool,
    pub preferred_gpu_index: Option<u32>,
}

#[derive(Debug, Clone)]
pub enum CaptureStatusEvent {
    BackendActive(String),
    FrameDropped,
    ResolutionChanged { width: u32, height: u32 },
    Warning(String),
    FatalError(String),
    Stopped,
}

pub struct CaptureSessionHandle {
    stop_flag: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<()>>,
}

impl CaptureSessionHandle {
    pub fn spawn(
        options: CaptureOptions,
        frame_tx: Sender<CaptureFrame>,
        status_tx: Sender<CaptureStatusEvent>,
        pool: Arc<FrameBufferPool>,
    ) -> Result<Self> {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop_flag);

        let join_handle = thread::Builder::new()
            .name("autocrop-capture".to_string())
            .spawn(move || {
                let res = wgc::run_wgc_capture_loop(
                    options,
                    frame_tx,
                    status_tx.clone(),
                    pool,
                    worker_stop,
                );

                if let Err(err) = res {
                    let _ = status_tx.try_send(CaptureStatusEvent::FatalError(err.to_string()));
                }
                let _ = status_tx.try_send(CaptureStatusEvent::Stopped);
            })
            .map_err(|e| AppError::Capture(format!("Failed to spawn capture thread: {e}")))?;

        Ok(Self {
            stop_flag,
            join_handle: Some(join_handle),
        })
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(h) = self.join_handle.take() {
            let _ = h.join();
        }
    }

    pub fn signal_stop(&self) {
        self.stop_flag.store(true, Ordering::Release);
    }
}

impl Drop for CaptureSessionHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

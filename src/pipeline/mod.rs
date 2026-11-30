use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, TrySendError, bounded};
use parking_lot::Mutex;
use xxhash_rust::xxh3::xxh3_64;

use crate::capture::monitor::MonitorInfo;
use crate::capture::{CaptureFrame, CaptureOptions, CaptureSessionHandle, CaptureStatusEvent};
use crate::config::{AppConfig, PngCompressionLevel, PngEncoderBackend, StopFlushPolicy};
use crate::error::{AppError, Result};
use crate::filtering::realtime::{RealtimeFilter, RealtimeRetention};
use crate::filtering::validation::ValidationState;
use crate::graphics::crop::CenterCropRect;
use crate::graphics::texture::{FrameBufferPool, PooledFrameBuffer};
use crate::inference::postprocess::Detection;
use crate::storage::png_encoder::encode_rgb24_png;
use crate::storage::writer::AtomicPngWriter;
use crate::telemetry::PipelineMetrics;

static GLOBAL_PREVIEW_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone)]
pub struct PreviewSnapshot {
    pub width: u32,
    pub height: u32,
    pub rgb24: Vec<u8>,
    pub detections: Vec<Detection>,
    pub frame_seq: u64,
}

#[derive(Debug, Clone)]
pub enum PipelineNotice {
    Info(String),
    Warning(String),
    Error(String),
    AutoStopped(String),
}

struct EncodeJob {
    rgb24: PooledFrameBuffer,
    width: u32,
    height: u32,
}

struct WriteJob {
    png_bytes: Vec<u8>,
}

pub struct CapturePipeline {
    capture_handle: Option<CaptureSessionHandle>,
    stage1_thread: Option<JoinHandle<()>>,
    encoder_threads: Vec<JoinHandle<()>>,
    writer_thread: Option<JoinHandle<()>>,
    status_thread: Option<JoinHandle<()>>,
    discard_on_stop: Arc<AtomicBool>,
    hard_stop: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    metrics: Arc<PipelineMetrics>,
    preview: Arc<Mutex<Option<PreviewSnapshot>>>,
    notice_rx: Receiver<PipelineNotice>,
}

impl CapturePipeline {
    pub fn start(
        config: &AppConfig,
        monitor: MonitorInfo,
        metrics: Arc<PipelineMetrics>,
        preview: Arc<Mutex<Option<PreviewSnapshot>>>,
    ) -> Result<Self> {
        CenterCropRect::compute(
            monitor.physical_width,
            monitor.physical_height,
            config.capture.crop_size,
        )?;

        let writer = Arc::new(AtomicPngWriter::new(
            config.capture.output_dir.clone(),
            config.capture.min_free_disk_mb,
        )?);

        // Load Real-Time AI Filter up front so model/runtime errors prevent starting capture.
        let mut realtime_filter = if config.ai.enabled && config.ai.realtime_enabled {
            let filter = RealtimeFilter::from_config(&config.ai)?;
            metrics.set_active_ep(filter.model_info().active_provider.clone());
            Some(filter)
        } else {
            None
        };

        metrics.reset_session_counters();
        let queue_cap = config.performance.frame_queue_size.clamp(2, 128);
        metrics.queue_capacity.store(queue_cap, Ordering::Relaxed);

        let crop_size = config.capture.crop_size;
        let frame_bytes = (crop_size as usize) * (crop_size as usize) * 3;
        let pool = FrameBufferPool::new(queue_cap * 2 + 4, frame_bytes);

        let (frame_tx, frame_rx) = bounded::<CaptureFrame>(queue_cap);
        let (status_tx, status_rx) = bounded::<CaptureStatusEvent>(64);
        let (encode_tx, encode_rx) = bounded::<EncodeJob>(queue_cap);
        let (write_tx, write_rx) = bounded::<WriteJob>(queue_cap);
        let (notice_tx, notice_rx) = bounded::<PipelineNotice>(64);

        let discard_on_stop = Arc::new(AtomicBool::new(false));
        let hard_stop = Arc::new(AtomicBool::new(false));
        let running = Arc::new(AtomicBool::new(true));

        let capture_options = CaptureOptions {
            monitor,
            crop_size,
            target_fps: config.capture.target_fps,
            include_cursor: config.capture.include_cursor,
            preferred_gpu_index: Some(config.performance.preferred_gpu_index as u32),
        };

        let capture_handle =
            CaptureSessionHandle::spawn(capture_options, frame_tx, status_tx, pool)?;

        let status_metrics = Arc::clone(&metrics);
        let status_notice = notice_tx.clone();
        let status_running = Arc::clone(&running);
        let status_thread = thread::Builder::new()
            .name("autocrop-status".to_string())
            .spawn(move || {
                while let Ok(evt) = status_rx.recv() {
                    match evt {
                        CaptureStatusEvent::BackendActive(name) => {
                            status_metrics.set_active_backend(name.clone());
                            let _ = status_notice.try_send(PipelineNotice::Info(format!(
                                "Capture active via {name}"
                            )));
                        }
                        CaptureStatusEvent::FrameDropped => {
                            status_metrics.dropped_frames.fetch_add(1, Ordering::Relaxed);
                        }
                        CaptureStatusEvent::ResolutionChanged { width, height } => {
                            let _ = status_notice.try_send(PipelineNotice::Info(format!(
                                "Monitor resolution updated to {width}x{height}; capture pool recreated"
                            )));
                        }
                        CaptureStatusEvent::Warning(msg) => {
                            let _ = status_notice.try_send(PipelineNotice::Warning(msg));
                        }
                        CaptureStatusEvent::FatalError(msg) => {
                            status_metrics.processing_errors.fetch_add(1, Ordering::Relaxed);
                            let _ = status_notice.try_send(PipelineNotice::Error(msg));
                        }
                        CaptureStatusEvent::Stopped => {
                            status_running.store(false, Ordering::Release);
                            status_metrics.set_active_backend("Idle");
                        }
                    }
                }
            })
            .map_err(|e| AppError::Capture(format!("Failed to spawn status thread: {e}")))?;

        let s1_metrics = Arc::clone(&metrics);
        let s1_preview = Arc::clone(&preview);
        let s1_discard = Arc::clone(&discard_on_stop);
        let s1_hard_stop = Arc::clone(&hard_stop);
        let s1_notice = notice_tx.clone();
        let skip_dups = config.capture.skip_duplicate_frames;
        let preview_interval =
            Duration::from_secs_f64(1.0 / (config.capture.preview_max_fps.clamp(1, 30) as f64));

        let stage1_thread = thread::Builder::new()
            .name("autocrop-filter-stage".to_string())
            .spawn(move || {
                let mut last_hash: Option<u64> = None;
                let mut last_preview_time: Option<Instant> = None;

                while let Ok(frame) = frame_rx.recv() {
                    s1_metrics
                        .queue_size
                        .store(frame_rx.len() + encode_tx.len(), Ordering::Relaxed);

                    if s1_discard.load(Ordering::Acquire) || s1_hard_stop.load(Ordering::Acquire) {
                        continue;
                    }

                    s1_metrics.record_captured_frame(frame.capture_duration, frame.crop_duration);

                    if skip_dups {
                        let hash = xxh3_64(frame.rgb24.as_slice());
                        if last_hash == Some(hash) {
                            s1_metrics.duplicate_frames.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        last_hash = Some(hash);
                    }

                    let mut frame_dets: Vec<Detection> = Vec::new();
                    let mut should_save = true;

                    if let Some(filter) = realtime_filter.as_mut() {
                        let (outcome, infer_dur) = filter.evaluate_frame(
                            frame.rgb24.as_slice(),
                            frame.width,
                            frame.height,
                        );
                        s1_metrics.record_inference_latency(infer_dur);
                        let retention = filter.decide_retention(&outcome);
                        match (outcome, retention) {
                            (
                                ValidationState::Valid {
                                    matched_detections, ..
                                },
                                RealtimeRetention::SavePositive,
                            ) => {
                                frame_dets = matched_detections;
                            }
                            (
                                ValidationState::Invalid { .. },
                                RealtimeRetention::SaveNegativeQuota,
                            ) => {
                                should_save = true;
                            }
                            (ValidationState::Invalid { .. }, _) => {
                                s1_metrics
                                    .filtered_out_images
                                    .fetch_add(1, Ordering::Relaxed);
                                should_save = false;
                            }
                            (ValidationState::ProcessingError { error }, _) => {
                                s1_metrics.processing_errors.fetch_add(1, Ordering::Relaxed);
                                let _ = s1_notice.try_send(PipelineNotice::Warning(format!(
                                    "Real-time inference error (frame skipped): {error}"
                                )));
                                should_save = false;
                            }
                            _ => {}
                        }
                    }

                    // Throttled live preview refresh independent of capture FPS.
                    let now = Instant::now();
                    let due_preview = last_preview_time
                        .is_none_or(|prev| now.duration_since(prev) >= preview_interval);
                    if due_preview {
                        last_preview_time = Some(now);
                        let seq = GLOBAL_PREVIEW_SEQ.fetch_add(1, Ordering::Relaxed);
                        *s1_preview.lock() = Some(PreviewSnapshot {
                            width: frame.width,
                            height: frame.height,
                            rgb24: frame.rgb24.as_slice().to_vec(),
                            detections: frame_dets,
                            frame_seq: seq,
                        });
                    }

                    if !should_save {
                        continue;
                    }

                    let job = EncodeJob {
                        rgb24: frame.rgb24,
                        width: frame.width,
                        height: frame.height,
                    };
                    if let Err(TrySendError::Full(_)) = encode_tx.try_send(job) {
                        s1_metrics.dropped_frames.fetch_add(1, Ordering::Relaxed);
                    }
                }
                s1_metrics.queue_size.store(0, Ordering::Relaxed);
            })
            .map_err(|e| AppError::Capture(format!("Failed to spawn stage 1 thread: {e}")))?;

        let encoder_count = if config.performance.encoder_workers > 0 {
            config.performance.encoder_workers.clamp(1, 16)
        } else {
            std::thread::available_parallelism()
                .map(|n| (n.get() / 2).clamp(2, 6))
                .unwrap_or(2)
        };

        let mut encoder_threads = Vec::with_capacity(encoder_count);
        for idx in 0..encoder_count {
            let rx = encode_rx.clone();
            let tx = write_tx.clone();
            let enc_metrics = Arc::clone(&metrics);
            let enc_discard = Arc::clone(&discard_on_stop);
            let enc_hard_stop = Arc::clone(&hard_stop);
            let enc_notice = notice_tx.clone();
            let compression: PngCompressionLevel = config.capture.png_compression;
            let backend: PngEncoderBackend = config.capture.png_encoder_backend;

            let handle = thread::Builder::new()
                .name(format!("autocrop-png-enc-{idx}"))
                .spawn(move || {
                    let mut scratch = Vec::with_capacity(256 * 1024);
                    while let Ok(job) = rx.recv() {
                        if enc_discard.load(Ordering::Acquire)
                            || enc_hard_stop.load(Ordering::Acquire)
                        {
                            continue;
                        }
                        let start = Instant::now();
                        let res = encode_rgb24_png(
                            job.rgb24.as_slice(),
                            job.width,
                            job.height,
                            compression,
                            backend,
                            &mut scratch,
                        );
                        let dur = start.elapsed();
                        drop(job.rgb24);

                        match res {
                            Ok(()) => {
                                enc_metrics.record_png_encode_latency(dur);
                                let payload = WriteJob {
                                    png_bytes: scratch.clone(),
                                };
                                if let Err(TrySendError::Full(_)) = tx.try_send(payload) {
                                    enc_metrics.dropped_frames.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            Err(err) => {
                                enc_metrics
                                    .processing_errors
                                    .fetch_add(1, Ordering::Relaxed);
                                let _ =
                                    enc_notice.try_send(PipelineNotice::Warning(err.to_string()));
                            }
                        }
                    }
                })
                .map_err(|e| AppError::Capture(format!("Failed to spawn encoder worker: {e}")))?;
            encoder_threads.push(handle);
        }
        drop(write_tx);

        let w_metrics = Arc::clone(&metrics);
        let w_discard = Arc::clone(&discard_on_stop);
        let w_hard_stop = Arc::clone(&hard_stop);
        let w_running = Arc::clone(&running);
        let w_notice = notice_tx;
        let max_saved = config.capture.max_saved_images;

        let writer_thread = thread::Builder::new()
            .name("autocrop-disk-writer".to_string())
            .spawn(move || {
                while let Ok(job) = write_rx.recv() {
                    if w_discard.load(Ordering::Acquire) || w_hard_stop.load(Ordering::Acquire) {
                        continue;
                    }
                    let byte_len = job.png_bytes.len() as u64;
                    match writer.write_png_atomic(&job.png_bytes) {
                        Ok(_saved_path) => {
                            w_metrics.record_saved_bytes(byte_len);
                            if max_saved > 0
                                && w_metrics.saved_images.load(Ordering::Relaxed) >= max_saved
                            {
                                w_hard_stop.store(true, Ordering::Release);
                                w_running.store(false, Ordering::Release);
                                let _ = w_notice.try_send(PipelineNotice::AutoStopped(format!(
                                    "Reached maximum saved image limit ({max_saved}). Capture stopped."
                                )));
                                break;
                            }
                        }
                        Err(AppError::InsufficientDiskSpace {
                            available_mb,
                            required_mb,
                            ..
                        }) => {
                            w_hard_stop.store(true, Ordering::Release);
                            w_running.store(false, Ordering::Release);
                            let _ = w_notice.try_send(PipelineNotice::AutoStopped(format!(
                                "Free disk space ({available_mb} MB) dropped below minimum ({required_mb} MB). Capture stopped."
                            )));
                            break;
                        }
                        Err(err) => {
                            w_metrics.processing_errors.fetch_add(1, Ordering::Relaxed);
                            let _ = w_notice.try_send(PipelineNotice::Error(err.to_string()));
                        }
                    }
                }
            })
            .map_err(|e| AppError::Capture(format!("Failed to spawn disk writer thread: {e}")))?;

        Ok(Self {
            capture_handle: Some(capture_handle),
            stage1_thread: Some(stage1_thread),
            encoder_threads,
            writer_thread: Some(writer_thread),
            status_thread: Some(status_thread),
            discard_on_stop,
            hard_stop,
            running,
            metrics,
            preview,
            notice_rx,
        })
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire) && !self.hard_stop.load(Ordering::Acquire)
    }

    pub fn poll_notices(&self) -> Vec<PipelineNotice> {
        let mut out = Vec::new();
        while let Ok(n) = self.notice_rx.try_recv() {
            out.push(n);
        }
        out
    }

    pub fn latest_preview(&self) -> Option<PreviewSnapshot> {
        self.preview.lock().clone()
    }

    pub fn stop(&mut self, policy: StopFlushPolicy) {
        self.running.store(false, Ordering::Release);
        if policy == StopFlushPolicy::DiscardQueued {
            self.discard_on_stop.store(true, Ordering::Release);
        }
        if let Some(mut cap) = self.capture_handle.take() {
            cap.stop();
        }
        if let Some(h) = self.stage1_thread.take() {
            let _ = h.join();
        }
        for h in self.encoder_threads.drain(..) {
            let _ = h.join();
        }
        if let Some(h) = self.writer_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.status_thread.take() {
            let _ = h.join();
        }
        self.metrics.set_active_backend("Idle");
        self.metrics.queue_size.store(0, Ordering::Relaxed);
    }
}

impl Drop for CapturePipeline {
    fn drop(&mut self) {
        self.stop(StopFlushPolicy::DiscardQueued);
    }
}

/// Lightweight live preview stream used while capture is idle so the user always sees
/// the exact center-cropped region in real time without encoding PNGs or writing to disk.
pub struct LivePreviewStream {
    capture_handle: Option<CaptureSessionHandle>,
    drain_thread: Option<JoinHandle<()>>,
    status_thread: Option<JoinHandle<()>>,
}

impl LivePreviewStream {
    pub fn start(
        config: &AppConfig,
        monitor: MonitorInfo,
        preview: Arc<Mutex<Option<PreviewSnapshot>>>,
    ) -> Result<Self> {
        CenterCropRect::compute(
            monitor.physical_width,
            monitor.physical_height,
            config.capture.crop_size,
        )?;

        let crop_size = config.capture.crop_size;
        let frame_bytes = (crop_size as usize) * (crop_size as usize) * 3;
        let pool = FrameBufferPool::new(4, frame_bytes);
        let (frame_tx, frame_rx) = bounded::<CaptureFrame>(2);
        let (status_tx, status_rx) = bounded::<CaptureStatusEvent>(16);

        let preview_fps = config.capture.preview_max_fps.clamp(1, 12) as f64;
        let capture_options = CaptureOptions {
            monitor,
            crop_size,
            target_fps: preview_fps,
            include_cursor: config.capture.include_cursor,
            preferred_gpu_index: Some(config.performance.preferred_gpu_index as u32),
        };

        let capture_handle =
            CaptureSessionHandle::spawn(capture_options, frame_tx, status_tx, pool)?;

        let status_thread = thread::Builder::new()
            .name("autocrop-preview-status".to_string())
            .spawn(move || while status_rx.recv().is_ok() {})
            .ok();

        let drain_thread = thread::Builder::new()
            .name("autocrop-preview-feed".to_string())
            .spawn(move || {
                while let Ok(frame) = frame_rx.recv() {
                    let seq = GLOBAL_PREVIEW_SEQ.fetch_add(1, Ordering::Relaxed);
                    *preview.lock() = Some(PreviewSnapshot {
                        width: frame.width,
                        height: frame.height,
                        rgb24: frame.rgb24.as_slice().to_vec(),
                        detections: Vec::new(),
                        frame_seq: seq,
                    });
                }
            })
            .ok();

        Ok(Self {
            capture_handle: Some(capture_handle),
            drain_thread,
            status_thread,
        })
    }

    pub fn stop(&mut self) {
        if let Some(mut cap) = self.capture_handle.take() {
            cap.stop();
        }
        if let Some(h) = self.drain_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.status_thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for LivePreviewStream {
    fn drop(&mut self) {
        self.stop();
    }
}

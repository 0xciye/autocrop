use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use parking_lot::{Condvar, Mutex};
use rayon::prelude::*;

use crate::config::AiFilterConfig;
use crate::error::{AppError, Result};
use crate::filtering::validation::{
    ValidationRule, ValidationState, max_negatives_to_keep, select_uniform_keep_mask,
    validate_detections,
};
use crate::inference::runtime::InferenceEngine;
use crate::storage::deletion::{DeletionAuditLog, safe_permanent_delete, scan_png_dataset};
use crate::storage::png_encoder::{DecodedImage, decode_png_rgb24};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BatchRunState {
    Idle,
    Running,
    Paused,
    Completed,
    Cancelled,
    Failed(String),
}

#[derive(Debug, Clone)]
pub struct BatchProgressSnapshot {
    pub state: BatchRunState,
    pub folder: Option<PathBuf>,
    pub dry_run: bool,
    pub total_images: usize,
    pub processed_images: usize,
    pub valid_images: usize,
    pub invalid_images: usize,
    pub kept_negative_images: usize,
    pub deleted_images: usize,
    pub processing_errors: usize,
    pub skipped_symlinks: usize,
    pub speed_imgs_per_sec: f64,
    pub eta_seconds: Option<f64>,
    pub elapsed_seconds: f64,
    pub audit_log_path: Option<PathBuf>,
    pub active_provider: String,
    pub last_message: String,
}

impl Default for BatchProgressSnapshot {
    fn default() -> Self {
        Self {
            state: BatchRunState::Idle,
            folder: None,
            dry_run: true,
            total_images: 0,
            processed_images: 0,
            valid_images: 0,
            invalid_images: 0,
            kept_negative_images: 0,
            deleted_images: 0,
            processing_errors: 0,
            skipped_symlinks: 0,
            speed_imgs_per_sec: 0.0,
            eta_seconds: None,
            elapsed_seconds: 0.0,
            audit_log_path: None,
            active_provider: "Not Loaded".to_string(),
            last_message: "Select a dataset folder and scan to begin.".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BatchFilterRequest {
    pub folder: PathBuf,
    pub include_subfolders: bool,
    pub dry_run: bool,
    pub decode_workers: usize,
    pub ai_config: AiFilterConfig,
    pub log_dir: PathBuf,
}

pub struct BatchFilterRunner {
    progress: Arc<Mutex<BatchProgressSnapshot>>,
    cancel_flag: Arc<AtomicBool>,
    pause_gate: Arc<(Mutex<bool>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl BatchFilterRunner {
    pub fn new() -> Self {
        Self {
            progress: Arc::new(Mutex::new(BatchProgressSnapshot::default())),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            pause_gate: Arc::new((Mutex::new(false), Condvar::new())),
            worker: None,
        }
    }

    pub fn snapshot(&self) -> BatchProgressSnapshot {
        self.progress.lock().clone()
    }

    pub fn is_running(&self) -> bool {
        let state = &self.progress.lock().state;
        matches!(state, BatchRunState::Running | BatchRunState::Paused)
    }

    pub fn scan_only(&self, folder: &Path, include_subfolders: bool) -> Result<(usize, usize)> {
        let scanned = scan_png_dataset(folder, include_subfolders)?;
        let count = scanned.png_files.len();
        let symlinks = scanned.skipped_symlinks;
        let mut p = self.progress.lock();
        p.folder = Some(scanned.root_canonical);
        p.total_images = count;
        p.processed_images = 0;
        p.valid_images = 0;
        p.invalid_images = 0;
        p.kept_negative_images = 0;
        p.deleted_images = 0;
        p.processing_errors = 0;
        p.skipped_symlinks = symlinks;
        p.speed_imgs_per_sec = 0.0;
        p.eta_seconds = None;
        p.elapsed_seconds = 0.0;
        p.state = BatchRunState::Idle;
        p.last_message = format!(
            "Scanned {count} PNG image(s){}",
            if symlinks > 0 {
                format!(" ({symlinks} symlink/junction entry skipped)")
            } else {
                String::new()
            }
        );
        Ok((count, symlinks))
    }

    pub fn start(&mut self, request: BatchFilterRequest) -> Result<()> {
        if self.is_running() {
            return Err(AppError::Config(
                "Batch filtering is already running. Cancel or wait for completion first."
                    .to_string(),
            ));
        }

        if let Some(old) = self.worker.take() {
            let _ = old.join();
        }

        self.cancel_flag.store(false, Ordering::Release);
        *self.pause_gate.0.lock() = false;

        let progress = Arc::clone(&self.progress);
        let cancel = Arc::clone(&self.cancel_flag);
        let pause = Arc::clone(&self.pause_gate);

        {
            let mut p = progress.lock();
            p.state = BatchRunState::Running;
            p.folder = Some(request.folder.clone());
            p.dry_run = request.dry_run;
            p.processed_images = 0;
            p.valid_images = 0;
            p.invalid_images = 0;
            p.kept_negative_images = 0;
            p.deleted_images = 0;
            p.processing_errors = 0;
            p.speed_imgs_per_sec = 0.0;
            p.eta_seconds = None;
            p.elapsed_seconds = 0.0;
            p.last_message = "Loading AI model and scanning folder...".to_string();
        }

        let handle = thread::Builder::new()
            .name("autocrop-batch-filter".to_string())
            .spawn(move || {
                if let Err(err) = execute_batch_job(request, &progress, &cancel, &pause) {
                    let mut p = progress.lock();
                    p.state = BatchRunState::Failed(err.to_string());
                    p.last_message = format!("Filtering aborted: {err}");
                }
            })
            .map_err(|e| AppError::Inference(format!("Failed to spawn batch thread: {e}")))?;

        self.worker = Some(handle);
        Ok(())
    }

    pub fn pause(&self) {
        let mut paused = self.pause_gate.0.lock();
        *paused = true;
        let mut p = self.progress.lock();
        if p.state == BatchRunState::Running {
            p.state = BatchRunState::Paused;
            p.last_message = "Batch filtering paused.".to_string();
        }
    }

    pub fn resume(&self) {
        let mut paused = self.pause_gate.0.lock();
        *paused = false;
        self.pause_gate.1.notify_all();
        let mut p = self.progress.lock();
        if p.state == BatchRunState::Paused {
            p.state = BatchRunState::Running;
            p.last_message = "Batch filtering resumed.".to_string();
        }
    }

    pub fn cancel(&mut self) {
        self.cancel_flag.store(true, Ordering::Release);
        {
            let mut paused = self.pause_gate.0.lock();
            *paused = false;
            self.pause_gate.1.notify_all();
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

impl Default for BatchFilterRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for BatchFilterRunner {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Synchronous batch execution helper also usable directly from integration tests and benchmarks.
pub fn run_batch_filtering_blocking(request: BatchFilterRequest) -> Result<BatchProgressSnapshot> {
    let progress = Arc::new(Mutex::new(BatchProgressSnapshot::default()));
    let cancel = Arc::new(AtomicBool::new(false));
    let pause = Arc::new((Mutex::new(false), Condvar::new()));
    execute_batch_job(request, &progress, &cancel, &pause)?;
    let snap = progress.lock().clone();
    Ok(snap)
}

fn execute_batch_job(
    request: BatchFilterRequest,
    progress: &Arc<Mutex<BatchProgressSnapshot>>,
    cancel_flag: &Arc<AtomicBool>,
    pause_gate: &Arc<(Mutex<bool>, Condvar)>,
) -> Result<()> {
    // Load and validate model before scanning or touching any files.
    let mut engine = InferenceEngine::load(&request.ai_config)?;
    let active_provider = engine.info().active_provider.clone();
    let batch_size = engine.effective_batch_size(request.ai_config.batch_size);

    let scanned = scan_png_dataset(&request.folder, request.include_subfolders)?;
    let total = scanned.png_files.len();

    let mut audit_log = DeletionAuditLog::create(&request.log_dir)?;
    let audit_path = audit_log.log_path().to_path_buf();

    {
        let mut p = progress.lock();
        p.folder = Some(scanned.root_canonical.clone());
        p.total_images = total;
        p.skipped_symlinks = scanned.skipped_symlinks;
        p.audit_log_path = Some(audit_path);
        p.active_provider = active_provider;
        p.dry_run = request.dry_run;
        p.last_message = if total == 0 {
            "No PNG files found in selected folder.".to_string()
        } else if request.dry_run {
            format!("Dry Run active on {total} PNG image(s) (batch size {batch_size}).")
        } else {
            format!(
                "Filtering {total} PNG image(s) with permanent delete (batch size {batch_size})."
            )
        };
    }

    if total == 0 {
        progress.lock().state = BatchRunState::Completed;
        return Ok(());
    }

    let decode_threads = if request.decode_workers > 0 {
        request.decode_workers.min(16)
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 8))
            .unwrap_or(4)
    };
    let decode_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(decode_threads)
        .thread_name(|i| format!("autocrop-decode-{i}"))
        .build()
        .map_err(|e| AppError::Inference(format!("Failed to build decode pool: {e}")))?;

    let rule = ValidationRule::from_config(&request.ai_config);
    let max_neg_pct = if request.ai_config.max_negative_percent.is_finite() {
        request.ai_config.max_negative_percent.clamp(0.0, 100.0)
    } else {
        0.0
    };
    let deferred_negative_cap = max_neg_pct > 0.0 && max_neg_pct < 100.0;

    struct PendingNegative {
        path: PathBuf,
        matched_count: usize,
        total_detections: usize,
        reason: String,
    }
    let mut pending_negatives: Vec<PendingNegative> = Vec::new();

    let start_time = Instant::now();
    // Bounded super-batch keeps peak RAM flat even for 100,000+ images.
    let chunk_size = (batch_size * 4).clamp(4, 64);

    for paths_chunk in scanned.png_files.chunks(chunk_size) {
        wait_if_paused(pause_gate, cancel_flag);
        if cancel_flag.load(Ordering::Acquire) {
            audit_log.flush()?;
            let mut p = progress.lock();
            p.state = BatchRunState::Cancelled;
            p.last_message = "Batch filtering cancelled by user.".to_string();
            return Ok(());
        }

        let decoded_items: Vec<(PathBuf, Result<DecodedImage>)> = decode_pool.install(|| {
            paths_chunk
                .par_iter()
                .map(|path| (path.clone(), decode_png_rgb24(path)))
                .collect()
        });

        let mut ok_images: Vec<(PathBuf, DecodedImage)> = Vec::with_capacity(decoded_items.len());
        let mut decode_errors = 0usize;

        for (path, res) in decoded_items {
            match res {
                Ok(img) => ok_images.push((path, img)),
                Err(err) => {
                    tracing::warn!(path = %path.display(), error = %err, "PNG decode failed; file preserved");
                    decode_errors += 1;
                }
            }
        }

        if decode_errors > 0 {
            let mut p = progress.lock();
            p.processing_errors += decode_errors;
            p.processed_images += decode_errors;
        }

        for batch in ok_images.chunks(batch_size) {
            wait_if_paused(pause_gate, cancel_flag);
            if cancel_flag.load(Ordering::Acquire) {
                audit_log.flush()?;
                let mut p = progress.lock();
                p.state = BatchRunState::Cancelled;
                p.last_message = "Batch filtering cancelled by user.".to_string();
                return Ok(());
            }

            let refs: Vec<(&[u8], u32, u32)> = batch
                .iter()
                .map(|(_, img)| (img.rgb24.as_slice(), img.width, img.height))
                .collect();

            let infer_res = engine.infer_batch(
                &refs,
                request.ai_config.confidence_threshold,
                request.ai_config.iou_threshold,
            );

            match infer_res {
                Ok(batch_dets) => {
                    let mut valid_inc = 0usize;
                    let mut invalid_inc = 0usize;
                    let mut kept_neg_inc = 0usize;
                    let mut deleted_inc = 0usize;
                    let mut err_inc = 0usize;

                    for ((path, _), dets) in batch.iter().zip(batch_dets.iter()) {
                        let outcome = validate_detections(dets, &rule);
                        match outcome {
                            ValidationState::Valid { .. } => {
                                valid_inc += 1;
                            }
                            ValidationState::Invalid {
                                matched_count,
                                total_detections,
                                reason,
                            } => {
                                invalid_inc += 1;
                                if max_neg_pct >= 100.0 {
                                    kept_neg_inc += 1;
                                    let _ = audit_log.record_kept_negative(
                                        request.dry_run,
                                        path,
                                        &reason,
                                        matched_count,
                                        total_detections,
                                    );
                                } else if deferred_negative_cap {
                                    pending_negatives.push(PendingNegative {
                                        path: path.clone(),
                                        matched_count,
                                        total_detections,
                                        reason,
                                    });
                                } else if request.dry_run {
                                    let _ = audit_log.record(
                                        true,
                                        path,
                                        &reason,
                                        matched_count,
                                        total_detections,
                                    );
                                } else {
                                    match safe_permanent_delete(
                                        &scanned.root_canonical,
                                        path,
                                        request.include_subfolders,
                                    ) {
                                        Ok(()) => {
                                            deleted_inc += 1;
                                            let _ = audit_log.record(
                                                false,
                                                path,
                                                &reason,
                                                matched_count,
                                                total_detections,
                                            );
                                        }
                                        Err(del_err) => {
                                            tracing::error!(
                                                path = %path.display(),
                                                error = %del_err,
                                                "Safe delete failed; file preserved"
                                            );
                                            err_inc += 1;
                                        }
                                    }
                                }
                            }
                            ValidationState::ProcessingError { error } => {
                                tracing::warn!(path = %path.display(), error = %error, "Validation error; file preserved");
                                err_inc += 1;
                            }
                        }
                    }

                    let elapsed = start_time.elapsed().as_secs_f64().max(0.001);
                    let mut p = progress.lock();
                    p.processed_images += batch.len();
                    p.valid_images += valid_inc;
                    p.invalid_images += invalid_inc;
                    p.kept_negative_images += kept_neg_inc;
                    p.deleted_images += deleted_inc;
                    p.processing_errors += err_inc;
                    p.elapsed_seconds = elapsed;
                    p.speed_imgs_per_sec = p.processed_images as f64 / elapsed;
                    let remaining = total.saturating_sub(p.processed_images);
                    p.eta_seconds = if p.speed_imgs_per_sec > 0.01 {
                        Some(remaining as f64 / p.speed_imgs_per_sec)
                    } else {
                        None
                    };
                }
                Err(err) => {
                    // Never delete any image when inference fails.
                    tracing::error!(error = %err, batch_len = batch.len(), "Batch inference error; preserving all files in batch");
                    let elapsed = start_time.elapsed().as_secs_f64().max(0.001);
                    let mut p = progress.lock();
                    p.processed_images += batch.len();
                    p.processing_errors += batch.len();
                    p.elapsed_seconds = elapsed;
                    p.speed_imgs_per_sec = p.processed_images as f64 / elapsed;
                }
            }
        }
    }

    if deferred_negative_cap && !pending_negatives.is_empty() {
        let valid_total = progress.lock().valid_images;
        let keep_count = max_negatives_to_keep(valid_total, pending_negatives.len(), max_neg_pct);
        let keep_mask = select_uniform_keep_mask(pending_negatives.len(), keep_count);

        {
            let mut p = progress.lock();
            p.last_message = format!(
                "Applying negative cap (<= {:.1}%): keeping {keep_count} of {} negative image(s)...",
                max_neg_pct,
                pending_negatives.len()
            );
        }

        for (neg, keep) in pending_negatives.into_iter().zip(keep_mask) {
            wait_if_paused(pause_gate, cancel_flag);
            if cancel_flag.load(Ordering::Acquire) {
                audit_log.flush()?;
                let mut p = progress.lock();
                p.state = BatchRunState::Cancelled;
                p.last_message = "Batch filtering cancelled by user.".to_string();
                return Ok(());
            }

            if keep {
                let _ = audit_log.record_kept_negative(
                    request.dry_run,
                    &neg.path,
                    &neg.reason,
                    neg.matched_count,
                    neg.total_detections,
                );
                progress.lock().kept_negative_images += 1;
            } else if request.dry_run {
                let _ = audit_log.record(
                    true,
                    &neg.path,
                    &neg.reason,
                    neg.matched_count,
                    neg.total_detections,
                );
            } else {
                match safe_permanent_delete(
                    &scanned.root_canonical,
                    &neg.path,
                    request.include_subfolders,
                ) {
                    Ok(()) => {
                        let _ = audit_log.record(
                            false,
                            &neg.path,
                            &neg.reason,
                            neg.matched_count,
                            neg.total_detections,
                        );
                        progress.lock().deleted_images += 1;
                    }
                    Err(del_err) => {
                        tracing::error!(
                            path = %neg.path.display(),
                            error = %del_err,
                            "Safe delete failed; file preserved"
                        );
                        progress.lock().processing_errors += 1;
                    }
                }
            }
        }
    }

    audit_log.flush()?;
    let elapsed = start_time.elapsed().as_secs_f64().max(0.001);
    let mut p = progress.lock();
    p.state = BatchRunState::Completed;
    p.elapsed_seconds = elapsed;
    p.speed_imgs_per_sec = p.processed_images as f64 / elapsed;
    p.eta_seconds = Some(0.0);
    p.last_message = if request.dry_run {
        if max_neg_pct > 0.0 || p.kept_negative_images > 0 {
            let would_delete = p.invalid_images.saturating_sub(p.kept_negative_images);
            format!(
                "Dry Run complete: {} positive, {} negative kept (cap {:.1}%), {} would be deleted, {} error(s).",
                p.valid_images,
                p.kept_negative_images,
                max_neg_pct,
                would_delete,
                p.processing_errors
            )
        } else {
            format!(
                "Dry Run complete: {} valid, {} would be deleted, {} error(s).",
                p.valid_images, p.invalid_images, p.processing_errors
            )
        }
    } else if max_neg_pct > 0.0 || p.kept_negative_images > 0 {
        format!(
            "Filtering complete: {} positive kept, {} negative kept (cap {:.1}%), {} permanently deleted, {} error(s).",
            p.valid_images,
            p.kept_negative_images,
            max_neg_pct,
            p.deleted_images,
            p.processing_errors
        )
    } else {
        format!(
            "Filtering complete: {} kept, {} permanently deleted, {} error(s).",
            p.valid_images, p.deleted_images, p.processing_errors
        )
    };
    Ok(())
}

fn wait_if_paused(pause_gate: &Arc<(Mutex<bool>, Condvar)>, cancel_flag: &Arc<AtomicBool>) {
    let (lock, cvar) = &**pause_gate;
    let mut paused = lock.lock();
    while *paused && !cancel_flag.load(Ordering::Acquire) {
        cvar.wait(&mut paused);
    }
}

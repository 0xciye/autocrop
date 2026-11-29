use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use chrono::Local;
use parking_lot::Mutex;

use crate::error::{AppError, Result};
use crate::telemetry::query_available_disk_mb;

#[derive(Debug)]
struct TimestampCounter {
    last_second: String,
    sequence: u32,
}

pub struct AtomicPngWriter {
    output_dir: PathBuf,
    min_free_disk_mb: u64,
    ts_counter: Mutex<TimestampCounter>,
    tmp_seq: AtomicU64,
    last_disk_check: Mutex<(Instant, Option<u64>)>,
}

impl AtomicPngWriter {
    pub fn new(output_dir: PathBuf, min_free_disk_mb: u64) -> Result<Self> {
        fs::create_dir_all(&output_dir).map_err(|e| AppError::StorageIo {
            path: output_dir.clone(),
            source: e,
        })?;

        verify_directory_writable(&output_dir)?;

        let avail = query_available_disk_mb(&output_dir);
        if min_free_disk_mb > 0
            && let Some(mb) = avail
            && mb < min_free_disk_mb
        {
            return Err(AppError::InsufficientDiskSpace {
                path: output_dir,
                available_mb: mb,
                required_mb: min_free_disk_mb,
            });
        }

        Ok(Self {
            output_dir,
            min_free_disk_mb,
            ts_counter: Mutex::new(TimestampCounter {
                last_second: String::new(),
                sequence: 0,
            }),
            tmp_seq: AtomicU64::new(1),
            last_disk_check: Mutex::new((Instant::now(), avail)),
        })
    }

    pub fn output_dir(&self) -> &Path {
        &self.output_dir
    }

    pub fn check_disk_space(&self, force: bool) -> Result<()> {
        if self.min_free_disk_mb == 0 {
            return Ok(());
        }
        let mut guard = self.last_disk_check.lock();
        let should_refresh = force || guard.0.elapsed() >= Duration::from_millis(500);
        if should_refresh {
            guard.1 = query_available_disk_mb(&self.output_dir);
            guard.0 = Instant::now();
        }
        if let Some(avail) = guard.1
            && avail < self.min_free_disk_mb
        {
            return Err(AppError::InsufficientDiskSpace {
                path: self.output_dir.clone(),
                available_mb: avail,
                required_mb: self.min_free_disk_mb,
            });
        }
        Ok(())
    }

    pub fn write_png_atomic(&self, png_bytes: &[u8]) -> Result<PathBuf> {
        self.check_disk_space(false)?;

        let tmp_id = self.tmp_seq.fetch_add(1, Ordering::Relaxed);
        let tmp_path = self.output_dir.join(format!(
            ".autocrop_tmp_{}_{}.part",
            std::process::id(),
            tmp_id
        ));

        let write_res = (|| -> std::io::Result<()> {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            file.write_all(png_bytes)?;
            file.flush()?;
            Ok(())
        })();

        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(AppError::StorageIo {
                path: tmp_path,
                source: err,
            });
        }

        // Loop with hard_link so an existing file can never be overwritten even under races.
        for _ in 0..10_000 {
            let candidate = self.next_candidate_path();
            match fs::hard_link(&tmp_path, &candidate) {
                Ok(()) => {
                    let _ = fs::remove_file(&tmp_path);
                    return Ok(candidate);
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(_) => {
                    // Fallback if filesystem lacks hard-link support (e.g. exFAT/FAT32).
                    if candidate.exists() {
                        continue;
                    }
                    match fs::rename(&tmp_path, &candidate) {
                        Ok(()) => return Ok(candidate),
                        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                        Err(e) => {
                            let _ = fs::remove_file(&tmp_path);
                            return Err(AppError::StorageIo {
                                path: candidate,
                                source: e,
                            });
                        }
                    }
                }
            }
        }

        let _ = fs::remove_file(&tmp_path);
        Err(AppError::StorageIo {
            path: self.output_dir.clone(),
            source: std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "Exhausted unique filename candidates",
            ),
        })
    }

    fn next_candidate_path(&self) -> PathBuf {
        let now_str = Local::now().format("%Y%m%d_%H%M%S").to_string();
        let mut guard = self.ts_counter.lock();
        if guard.last_second == now_str {
            guard.sequence += 1;
        } else {
            guard.last_second = now_str.clone();
            guard.sequence = 1;
        }
        let seq = guard.sequence;
        drop(guard);
        self.output_dir
            .join(format!("capture_{now_str}_{seq:03}.png"))
    }
}

fn verify_directory_writable(dir: &Path) -> Result<()> {
    let probe = dir.join(format!(".autocrop_write_probe_{}", std::process::id()));
    let res = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&probe);
    match res {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            Ok(())
        }
        Err(err) => Err(AppError::StorageIo {
            path: dir.to_path_buf(),
            source: err,
        }),
    }
}

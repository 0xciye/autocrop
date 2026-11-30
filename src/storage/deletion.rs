use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::os::windows::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::Local;
use serde::Serialize;

use crate::error::{AppError, Result};

static AUDIT_LOG_SEQ: AtomicU64 = AtomicU64::new(1);

const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;

#[derive(Debug, Clone)]
pub struct ScannedDataset {
    pub root_canonical: PathBuf,
    pub png_files: Vec<PathBuf>,
    pub skipped_symlinks: usize,
}

pub fn is_reparse_or_symlink(path: &Path) -> std::io::Result<bool> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() {
        return Ok(true);
    }
    Ok((meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0)
}

pub fn scan_png_dataset(root: &Path, include_subfolders: bool) -> Result<ScannedDataset> {
    if !root.exists() || !root.is_dir() {
        return Err(AppError::UnsafePath(format!(
            "Dataset path is not an existing directory: {}",
            root.display()
        )));
    }
    let root_canonical = fs::canonicalize(root).map_err(|e| AppError::StorageIo {
        path: root.to_path_buf(),
        source: e,
    })?;

    let mut png_files = Vec::new();
    let mut skipped_symlinks = 0usize;
    scan_dir_inner(
        &root_canonical,
        &root_canonical,
        include_subfolders,
        &mut png_files,
        &mut skipped_symlinks,
    )?;
    png_files.sort();

    Ok(ScannedDataset {
        root_canonical,
        png_files,
        skipped_symlinks,
    })
}

fn scan_dir_inner(
    root_canonical: &Path,
    dir: &Path,
    include_subfolders: bool,
    out_files: &mut Vec<PathBuf>,
    skipped_symlinks: &mut usize,
) -> Result<()> {
    let entries = fs::read_dir(dir).map_err(|e| AppError::StorageIo {
        path: dir.to_path_buf(),
        source: e,
    })?;

    for entry in entries {
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        match is_reparse_or_symlink(&path) {
            Ok(true) => {
                *skipped_symlinks += 1;
                continue;
            }
            Err(_) => continue,
            Ok(false) => {}
        }

        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };

        if meta.is_dir() {
            if include_subfolders && let Ok(canon_dir) = fs::canonicalize(&path) {
                if canon_dir.starts_with(root_canonical) {
                    scan_dir_inner(
                        root_canonical,
                        &canon_dir,
                        include_subfolders,
                        out_files,
                        skipped_symlinks,
                    )?;
                } else {
                    *skipped_symlinks += 1;
                }
            }
            continue;
        }

        if meta.is_file()
            && has_png_extension(&path)
            && let Ok(canon_file) = fs::canonicalize(&path)
        {
            if canon_file.starts_with(root_canonical) {
                out_files.push(canon_file);
            } else {
                *skipped_symlinks += 1;
            }
        }
    }
    Ok(())
}

/// Permanently deletes a single PNG file strictly inside `root_canonical`.
/// Refuses symlinks, junctions, non-PNG files, and any path escaping the root scope.
pub fn safe_permanent_delete(
    root_canonical: &Path,
    target: &Path,
    include_subfolders: bool,
) -> Result<()> {
    if !has_png_extension(target) {
        return Err(AppError::UnsafePath(format!(
            "Refused to delete non-PNG file: {}",
            target.display()
        )));
    }

    if is_reparse_or_symlink(target).unwrap_or(true) {
        return Err(AppError::UnsafePath(format!(
            "Refused to delete symlink or reparse point: {}",
            target.display()
        )));
    }

    let parent = target.parent().ok_or_else(|| {
        AppError::UnsafePath(format!(
            "Target has no parent directory: {}",
            target.display()
        ))
    })?;
    let canon_parent = fs::canonicalize(parent).map_err(|e| AppError::StorageIo {
        path: parent.to_path_buf(),
        source: e,
    })?;

    let within_scope = if include_subfolders {
        canon_parent.starts_with(root_canonical)
    } else {
        canon_parent == root_canonical
    };

    if !within_scope {
        return Err(AppError::UnsafePath(format!(
            "Refused to delete file outside selected folder scope: {}",
            target.display()
        )));
    }

    let canon_target = fs::canonicalize(target).map_err(|e| AppError::StorageIo {
        path: target.to_path_buf(),
        source: e,
    })?;
    if !canon_target.starts_with(root_canonical) {
        return Err(AppError::UnsafePath(format!(
            "Canonical target escapes selected folder: {}",
            canon_target.display()
        )));
    }

    fs::remove_file(&canon_target).map_err(|e| AppError::StorageIo {
        path: canon_target,
        source: e,
    })
}

fn has_png_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
}

#[derive(Debug, Serialize)]
pub struct DeletionLogEntry {
    pub timestamp: String,
    pub action: String,
    pub path: String,
    pub reason: String,
    pub matched_objects: usize,
    pub total_detections: usize,
}

pub struct DeletionAuditLog {
    path: PathBuf,
    writer: BufWriter<File>,
}

impl DeletionAuditLog {
    pub fn create(log_dir: &Path) -> Result<Self> {
        fs::create_dir_all(log_dir).map_err(|e| AppError::StorageIo {
            path: log_dir.to_path_buf(),
            source: e,
        })?;
        let seq = AUDIT_LOG_SEQ.fetch_add(1, Ordering::Relaxed);
        let filename = format!(
            "filter_audit_{}_{:03}.jsonl",
            Local::now().format("%Y%m%d_%H%M%S_%3f"),
            seq
        );
        let path = log_dir.join(filename);
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| AppError::StorageIo {
                path: path.clone(),
                source: e,
            })?;
        Ok(Self {
            path,
            writer: BufWriter::new(file),
        })
    }

    pub fn log_path(&self) -> &Path {
        &self.path
    }

    pub fn record(
        &mut self,
        dry_run: bool,
        file_path: &Path,
        reason: &str,
        matched_objects: usize,
        total_detections: usize,
    ) -> Result<()> {
        let action = if dry_run {
            "dry_run_would_delete"
        } else {
            "permanently_deleted"
        };
        self.write_entry(action, file_path, reason, matched_objects, total_detections)
    }

    pub fn record_kept_negative(
        &mut self,
        dry_run: bool,
        file_path: &Path,
        reason: &str,
        matched_objects: usize,
        total_detections: usize,
    ) -> Result<()> {
        let action = if dry_run {
            "dry_run_would_keep_negative"
        } else {
            "kept_negative_quota"
        };
        self.write_entry(action, file_path, reason, matched_objects, total_detections)
    }

    fn write_entry(
        &mut self,
        action: &str,
        file_path: &Path,
        reason: &str,
        matched_objects: usize,
        total_detections: usize,
    ) -> Result<()> {
        let entry = DeletionLogEntry {
            timestamp: Local::now().to_rfc3339(),
            action: action.to_string(),
            path: file_path.display().to_string(),
            reason: reason.to_string(),
            matched_objects,
            total_detections,
        };
        serde_json::to_writer(&mut self.writer, &entry)
            .map_err(|e| AppError::Config(format!("Failed to serialize audit log: {e}")))?;
        self.writer
            .write_all(b"\n")
            .map_err(|e| AppError::StorageIo {
                path: self.path.clone(),
                source: e,
            })
    }

    pub fn flush(&mut self) -> Result<()> {
        self.writer.flush().map_err(|e| AppError::StorageIo {
            path: self.path.clone(),
            source: e,
        })
    }
}

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{AppError, Result};
use crate::inference::adapters::ResolvedAdapter;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputPrecision {
    Fp32,
    Fp16,
}

impl InputPrecision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "FP32",
            Self::Fp16 => "FP16",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub path: PathBuf,
    pub input_name: String,
    pub output_name: String,
    pub input_shape: Vec<i64>,
    pub output_shape: Vec<i64>,
    pub input_width: u32,
    pub input_height: u32,
    pub input_precision: InputPrecision,
    pub output_precision: InputPrecision,
    pub dynamic_batch: bool,
    pub static_batch_size: usize,
    pub adapter: ResolvedAdapter,
    pub labels: Vec<String>,
    pub active_provider: String,
    pub warmup_latency_ms: f64,
}

impl ModelInfo {
    pub fn summary_line(&self) -> String {
        format!(
            "{} | {}x{} {} | {} | {} classes | {} | Warm-up {:.1} ms",
            self.path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("model.onnx"),
            self.input_width,
            self.input_height,
            self.input_precision.as_str(),
            self.adapter.display_name(),
            self.labels.len(),
            self.active_provider,
            self.warmup_latency_ms
        )
    }
}

pub fn load_labels_file(path: &Path) -> Result<Vec<String>> {
    let text = fs::read_to_string(path).map_err(|e| {
        AppError::Config(format!(
            "Failed to read labels file {}: {e}",
            path.display()
        ))
    })?;

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "json" {
        if let Ok(arr) = serde_json::from_str::<Vec<String>>(&text) {
            return Ok(arr);
        }
        if let Ok(map) = serde_json::from_str::<BTreeMap<String, String>>(&text) {
            let mut indexed: BTreeMap<usize, String> = BTreeMap::new();
            for (k, v) in map {
                if let Ok(id) = k.parse::<usize>() {
                    indexed.insert(id, v);
                }
            }
            return Ok(indexed_map_to_vec(indexed));
        }
        return Err(AppError::Config(
            "JSON labels file must be an array of strings or an {\"0\": \"label\"} map".to_string(),
        ));
    }

    if ext == "yaml" || ext == "yml" {
        let parsed = parse_yaml_names(&text);
        if !parsed.is_empty() {
            return Ok(parsed);
        }
    }

    let lines: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(ToString::to_string)
        .collect();
    Ok(lines)
}

/// Parses Ultralytics ONNX metadata `names` (Python dict syntax like `{0: 'person', 1: 'car'}`).
pub fn parse_onnx_metadata_names(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if let Ok(arr) = serde_json::from_str::<Vec<String>>(trimmed) {
        return arr;
    }

    let normalized = trimmed.replace('\'', "\"");
    if let Ok(map) = serde_json::from_str::<BTreeMap<String, String>>(&normalized) {
        let mut indexed = BTreeMap::new();
        for (k, v) in map {
            if let Ok(id) = k.trim().parse::<usize>() {
                indexed.insert(id, v);
            }
        }
        if !indexed.is_empty() {
            return indexed_map_to_vec(indexed);
        }
    }

    // Fallback parser for unquoted integer keys: {0: 'person', 1: 'bicycle'}
    let inner = trimmed
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .unwrap_or(trimmed);
    let mut indexed = BTreeMap::new();
    for entry in inner.split(',') {
        let Some((k, v)) = entry.split_once(':') else {
            continue;
        };
        let Ok(id) = k
            .trim()
            .trim_matches(|c| c == '"' || c == '\'')
            .parse::<usize>()
        else {
            continue;
        };
        let name = v.trim().trim_matches(|c| c == '"' || c == '\'').to_string();
        if !name.is_empty() {
            indexed.insert(id, name);
        }
    }
    indexed_map_to_vec(indexed)
}

fn parse_yaml_names(text: &str) -> Vec<String> {
    let mut in_names = false;
    let mut indexed = BTreeMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with("names:") {
            in_names = true;
            let rest = trimmed.trim_start_matches("names:").trim();
            if rest.starts_with('[') && rest.ends_with(']') {
                return rest[1..rest.len() - 1]
                    .split(',')
                    .map(|s| s.trim().trim_matches(|c| c == '"' || c == '\'').to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            continue;
        }
        if in_names {
            if !line.starts_with(' ') && !line.starts_with('\t') && !trimmed.starts_with('-') {
                break;
            }
            if let Some(item) = trimmed.strip_prefix('-') {
                let next_id = indexed.keys().next_back().map_or(0, |k| k + 1);
                indexed.insert(
                    next_id,
                    item.trim()
                        .trim_matches(|c| c == '"' || c == '\'')
                        .to_string(),
                );
            } else if let Some((k, v)) = trimmed.split_once(':')
                && let Ok(id) = k.trim().parse::<usize>()
            {
                indexed.insert(
                    id,
                    v.trim().trim_matches(|c| c == '"' || c == '\'').to_string(),
                );
            }
        }
    }
    indexed_map_to_vec(indexed)
}

fn indexed_map_to_vec(map: BTreeMap<usize, String>) -> Vec<String> {
    let Some(&max_id) = map.keys().next_back() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(max_id + 1);
    for id in 0..=max_id {
        out.push(
            map.get(&id)
                .cloned()
                .unwrap_or_else(|| format!("class_{id}")),
        );
    }
    out
}

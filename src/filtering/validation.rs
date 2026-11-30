use crate::config::AiFilterConfig;
use crate::inference::postprocess::Detection;

#[derive(Debug, Clone)]
pub struct ValidationRule {
    pub confidence_threshold: f32,
    pub min_object_count: usize,
    pub allowed_classes: Vec<usize>,
}

impl Default for ValidationRule {
    fn default() -> Self {
        Self {
            confidence_threshold: 0.50,
            min_object_count: 1,
            allowed_classes: Vec::new(),
        }
    }
}

impl ValidationRule {
    pub fn from_config(config: &AiFilterConfig) -> Self {
        Self {
            confidence_threshold: config.confidence_threshold,
            min_object_count: config.min_object_count,
            allowed_classes: config.allowed_classes.clone(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum ValidationState {
    Valid {
        matched_count: usize,
        matched_detections: Vec<Detection>,
    },
    Invalid {
        matched_count: usize,
        total_detections: usize,
        reason: String,
    },
    ProcessingError {
        error: String,
    },
}

impl ValidationState {
    pub fn is_valid(&self) -> bool {
        matches!(self, Self::Valid { .. })
    }

    /// Only explicitly invalid images may be discarded or permanently deleted.
    pub fn is_deletable(&self) -> bool {
        matches!(self, Self::Invalid { .. })
    }

    pub fn is_error(&self) -> bool {
        matches!(self, Self::ProcessingError { .. })
    }
}

pub fn validate_detections(detections: &[Detection], rule: &ValidationRule) -> ValidationState {
    let min_required = rule.min_object_count.max(1);
    let mut matched = Vec::new();

    for det in detections {
        if !det.confidence.is_finite() || det.confidence < rule.confidence_threshold {
            continue;
        }
        let class_allowed =
            rule.allowed_classes.is_empty() || rule.allowed_classes.contains(&det.class_id);
        if class_allowed {
            matched.push(det.clone());
        }
    }

    let matched_count = matched.len();

    if matched_count >= min_required {
        ValidationState::Valid {
            matched_count,
            matched_detections: matched,
        }
    } else {
        let reason = if detections.is_empty() {
            format!(
                "No objects detected above confidence {:.2} (required >= {min_required})",
                rule.confidence_threshold
            )
        } else if !rule.allowed_classes.is_empty() && matched_count == 0 {
            format!(
                "Detected {} object(s), but none matched allowed class IDs {:?} with confidence >= {:.2}",
                detections.len(),
                rule.allowed_classes,
                rule.confidence_threshold
            )
        } else {
            format!(
                "Matched {matched_count} valid object(s), fewer than minimum required {min_required}"
            )
        };

        ValidationState::Invalid {
            matched_count,
            total_detections: detections.len(),
            reason,
        }
    }
}

/// Computes the maximum number of negative images that can be kept alongside `positive_count`
/// positive images so that `kept_negatives / (positive_count + kept_negatives) <= max_negative_percent / 100`.
pub fn max_negatives_to_keep(
    positive_count: usize,
    total_negatives: usize,
    max_negative_percent: f32,
) -> usize {
    if total_negatives == 0 || !max_negative_percent.is_finite() || max_negative_percent <= 0.0 {
        return 0;
    }
    if max_negative_percent >= 100.0 {
        return total_negatives;
    }
    let p = max_negative_percent as f64;
    let raw = (positive_count as f64) * p / (100.0 - p);
    let quota = (raw + 1e-9).floor().max(0.0) as usize;
    quota.min(total_negatives)
}

/// Real-time streaming check: returns true if keeping one more negative frame keeps
/// the session's negative share within `max_negative_percent`.
pub fn should_keep_negative_realtime(
    kept_positives: u64,
    kept_negatives: u64,
    max_negative_percent: f32,
) -> bool {
    if !max_negative_percent.is_finite() || max_negative_percent <= 0.0 {
        return false;
    }
    if max_negative_percent >= 100.0 {
        return true;
    }
    let new_neg = (kept_negatives + 1) as f64;
    let new_total = (kept_positives + kept_negatives + 1) as f64;
    (new_neg * 100.0) <= (max_negative_percent as f64) * new_total + 1e-9
}

/// Selects `keep` evenly-spaced indices across `0..total` so kept negative samples
/// are distributed across the full dataset instead of clustering at the start.
pub fn select_uniform_keep_mask(total: usize, keep: usize) -> Vec<bool> {
    let mut mask = vec![false; total];
    if total == 0 || keep == 0 {
        return mask;
    }
    if keep >= total {
        mask.fill(true);
        return mask;
    }
    let total_u = total as u128;
    let keep_u = keep as u128;
    let half = total_u / 2;
    for k in 0..keep_u {
        let idx = ((k * total_u + half) / keep_u) as usize;
        mask[idx.min(total - 1)] = true;
    }
    mask
}

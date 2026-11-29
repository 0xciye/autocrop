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

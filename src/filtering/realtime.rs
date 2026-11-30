use std::time::{Duration, Instant};

use crate::config::AiFilterConfig;
use crate::error::Result;
use crate::filtering::validation::{
    ValidationRule, ValidationState, should_keep_negative_realtime, validate_detections,
};
use crate::inference::model::ModelInfo;
use crate::inference::runtime::InferenceEngine;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RealtimeRetention {
    SavePositive,
    SaveNegativeQuota,
    DiscardNegative,
    SkipError,
}

pub struct RealtimeFilter {
    engine: InferenceEngine,
    rule: ValidationRule,
    iou_threshold: f32,
    max_negative_percent: f32,
    kept_positives: u64,
    kept_negatives: u64,
}

impl RealtimeFilter {
    pub fn from_config(config: &AiFilterConfig) -> Result<Self> {
        let engine = InferenceEngine::load(config)?;
        let rule = ValidationRule::from_config(config);
        Ok(Self {
            engine,
            rule,
            iou_threshold: config.iou_threshold,
            max_negative_percent: config.max_negative_percent.clamp(0.0, 100.0),
            kept_positives: 0,
            kept_negatives: 0,
        })
    }

    pub fn from_engine(engine: InferenceEngine, rule: ValidationRule, iou_threshold: f32) -> Self {
        Self {
            engine,
            rule,
            iou_threshold,
            max_negative_percent: 0.0,
            kept_positives: 0,
            kept_negatives: 0,
        }
    }

    pub fn with_max_negative_percent(mut self, max_negative_percent: f32) -> Self {
        self.max_negative_percent = if max_negative_percent.is_finite() {
            max_negative_percent.clamp(0.0, 100.0)
        } else {
            0.0
        };
        self
    }

    pub fn model_info(&self) -> &ModelInfo {
        self.engine.info()
    }

    pub fn update_rule(&mut self, rule: ValidationRule, iou_threshold: f32) {
        self.rule = rule;
        self.iou_threshold = iou_threshold;
    }

    pub fn kept_counts(&self) -> (u64, u64) {
        (self.kept_positives, self.kept_negatives)
    }

    pub fn decide_retention(&mut self, outcome: &ValidationState) -> RealtimeRetention {
        match outcome {
            ValidationState::Valid { .. } => {
                self.kept_positives += 1;
                RealtimeRetention::SavePositive
            }
            ValidationState::Invalid { .. } => {
                if should_keep_negative_realtime(
                    self.kept_positives,
                    self.kept_negatives,
                    self.max_negative_percent,
                ) {
                    self.kept_negatives += 1;
                    RealtimeRetention::SaveNegativeQuota
                } else {
                    RealtimeRetention::DiscardNegative
                }
            }
            ValidationState::ProcessingError { .. } => RealtimeRetention::SkipError,
        }
    }

    pub fn evaluate_frame(
        &mut self,
        rgb24: &[u8],
        width: u32,
        height: u32,
    ) -> (ValidationState, Duration) {
        let start = Instant::now();
        let res = self.engine.infer_single(
            rgb24,
            width,
            height,
            self.rule.confidence_threshold,
            self.iou_threshold,
        );
        let dur = start.elapsed();

        match res {
            Ok(detections) => (validate_detections(&detections, &self.rule), dur),
            Err(err) => (
                ValidationState::ProcessingError {
                    error: err.to_string(),
                },
                dur,
            ),
        }
    }
}

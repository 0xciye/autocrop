use std::time::{Duration, Instant};

use crate::config::AiFilterConfig;
use crate::error::Result;
use crate::filtering::validation::{ValidationRule, ValidationState, validate_detections};
use crate::inference::model::ModelInfo;
use crate::inference::runtime::InferenceEngine;

pub struct RealtimeFilter {
    engine: InferenceEngine,
    rule: ValidationRule,
    iou_threshold: f32,
}

impl RealtimeFilter {
    pub fn from_config(config: &AiFilterConfig) -> Result<Self> {
        let engine = InferenceEngine::load(config)?;
        let rule = ValidationRule {
            confidence_threshold: config.confidence_threshold,
            min_object_count: config.min_object_count,
            allowed_classes: config.allowed_classes.clone(),
        };
        Ok(Self {
            engine,
            rule,
            iou_threshold: config.iou_threshold,
        })
    }

    pub fn from_engine(engine: InferenceEngine, rule: ValidationRule, iou_threshold: f32) -> Self {
        Self {
            engine,
            rule,
            iou_threshold,
        }
    }

    pub fn model_info(&self) -> &ModelInfo {
        self.engine.info()
    }

    pub fn update_rule(&mut self, rule: ValidationRule, iou_threshold: f32) {
        self.rule = rule;
        self.iou_threshold = iou_threshold;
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

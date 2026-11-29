use crate::inference::preprocess::LetterboxMeta;

#[derive(Debug, Clone)]
pub struct Detection {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub confidence: f32,
    pub class_id: usize,
    pub class_name: Option<String>,
}

impl Detection {
    pub fn area(&self) -> f32 {
        (self.x2 - self.x1).max(0.0) * (self.y2 - self.y1).max(0.0)
    }
}

pub fn compute_iou(a: &Detection, b: &Detection) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let union = a.area() + b.area() - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

pub fn unletterbox_xyxy(
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    meta: LetterboxMeta,
) -> (f32, f32, f32, f32) {
    let inv_scale = if meta.scale > 0.0 {
        1.0 / meta.scale
    } else {
        1.0
    };
    let ux1 = ((x1 - meta.pad_x) * inv_scale).clamp(0.0, meta.src_width as f32);
    let uy1 = ((y1 - meta.pad_y) * inv_scale).clamp(0.0, meta.src_height as f32);
    let ux2 = ((x2 - meta.pad_x) * inv_scale).clamp(0.0, meta.src_width as f32);
    let uy2 = ((y2 - meta.pad_y) * inv_scale).clamp(0.0, meta.src_height as f32);
    (ux1.min(ux2), uy1.min(uy2), ux1.max(ux2), uy1.max(uy2))
}

pub fn nms_per_class(mut candidates: Vec<Detection>, iou_threshold: f32) -> Vec<Detection> {
    candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut kept: Vec<Detection> = Vec::new();
    let mut suppressed = vec![false; candidates.len()];

    for i in 0..candidates.len() {
        if suppressed[i] {
            continue;
        }
        let current = &candidates[i];
        kept.push(current.clone());
        for j in (i + 1)..candidates.len() {
            if suppressed[j] {
                continue;
            }
            if candidates[j].class_id == current.class_id
                && compute_iou(current, &candidates[j]) > iou_threshold
            {
                suppressed[j] = true;
            }
        }
    }

    kept
}

use crate::config::ModelArchitecture;
use crate::error::{AppError, Result};
use crate::inference::postprocess::{Detection, nms_per_class, unletterbox_xyxy};
use crate::inference::preprocess::LetterboxMeta;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedAdapter {
    YoloV8ChannelFirst,
    YoloV8ChannelLast,
    YoloV5,
    YoloV10PostNms,
}

impl ResolvedAdapter {
    pub fn display_name(self) -> &'static str {
        match self {
            Self::YoloV8ChannelFirst => "YOLOv8/YOLO11 [B, 4+C, N]",
            Self::YoloV8ChannelLast => "YOLOv8/YOLO11 [B, N, 4+C]",
            Self::YoloV5 => "YOLOv5 [B, N, 5+C]",
            Self::YoloV10PostNms => "YOLOv10 / Post-NMS [B, N, 6]",
        }
    }
}

pub fn resolve_adapter(
    requested: ModelArchitecture,
    output_shape: &[i64],
) -> Result<ResolvedAdapter> {
    if output_shape.len() == 2 {
        let cols = output_shape[1];
        if cols == 6 {
            return Ok(ResolvedAdapter::YoloV10PostNms);
        }
        return Err(AppError::IncompatibleModel(format!(
            "Unsupported 2D output tensor shape {output_shape:?} (expected [N, 6] or 3D [B, ...])"
        )));
    }

    if output_shape.len() != 3 {
        return Err(AppError::IncompatibleModel(format!(
            "Unsupported output tensor rank {} with shape {output_shape:?} (expected 3D detection tensor)",
            output_shape.len()
        )));
    }

    let d1 = output_shape[1];
    let d2 = output_shape[2];

    match requested {
        ModelArchitecture::YoloV10 | ModelArchitecture::GenericPostNms => {
            if d2 == 6 || d2 <= 0 {
                Ok(ResolvedAdapter::YoloV10PostNms)
            } else {
                Err(AppError::IncompatibleModel(format!(
                    "Requested Post-NMS/YOLOv10 adapter expects last dim == 6, got {output_shape:?}"
                )))
            }
        }
        ModelArchitecture::YoloV5 => {
            if d2 >= 6 || d2 <= 0 {
                Ok(ResolvedAdapter::YoloV5)
            } else {
                Err(AppError::IncompatibleModel(format!(
                    "Requested YOLOv5 adapter expects last dim >= 6 (5 + classes), got {output_shape:?}"
                )))
            }
        }
        ModelArchitecture::YoloV8 | ModelArchitecture::Yolo11 => {
            if d1 > 0 && d2 > 0 && d1 > d2 && d2 >= 5 {
                Ok(ResolvedAdapter::YoloV8ChannelLast)
            } else if d1 >= 5 || d1 <= 0 {
                Ok(ResolvedAdapter::YoloV8ChannelFirst)
            } else {
                Err(AppError::IncompatibleModel(format!(
                    "Requested YOLOv8/YOLO11 adapter is incompatible with output shape {output_shape:?}"
                )))
            }
        }
        ModelArchitecture::Auto => {
            if d2 == 6 {
                Ok(ResolvedAdapter::YoloV10PostNms)
            } else if d1 > 0 && d2 > 0 {
                if d1 >= 5 && d1 < d2 {
                    Ok(ResolvedAdapter::YoloV8ChannelFirst)
                } else if d2 >= 6 && d1 > d2 {
                    // Heuristic: classic YOLOv5 exports [B, 25200, 85] whereas transposed v8 is [B, 8400, 84].
                    if d2 == 85 || d1 == 25200 {
                        Ok(ResolvedAdapter::YoloV5)
                    } else {
                        Ok(ResolvedAdapter::YoloV8ChannelLast)
                    }
                } else {
                    Err(AppError::IncompatibleModel(format!(
                        "Could not auto-detect object detection layout for output shape {output_shape:?}"
                    )))
                }
            } else {
                // Dynamic dims: defer exact disambiguation to runtime tensor shape.
                Ok(ResolvedAdapter::YoloV8ChannelFirst)
            }
        }
    }
}

pub fn decode_batch_output(
    adapter: ResolvedAdapter,
    data: &[f32],
    shape: &[usize],
    metas: &[LetterboxMeta],
    conf_threshold: f32,
    iou_threshold: f32,
    labels: &[String],
) -> Result<Vec<Vec<Detection>>> {
    match shape.len() {
        2 => {
            if metas.len() != 1 || shape[1] != 6 {
                return Err(AppError::IncompatibleModel(format!(
                    "Unexpected 2D output shape {shape:?} for batch size {}",
                    metas.len()
                )));
            }
            let dets = decode_post_nms_single(data, shape[0], metas[0], conf_threshold, labels);
            Ok(vec![dets])
        }
        3 => {
            let batch = shape[0];
            let d1 = shape[1];
            let d2 = shape[2];
            if batch != metas.len() {
                return Err(AppError::Inference(format!(
                    "Output batch size {batch} does not match input batch size {}",
                    metas.len()
                )));
            }
            let stride = d1 * d2;
            if data.len() < batch * stride {
                return Err(AppError::Inference(format!(
                    "Output tensor buffer too small: {} < {}",
                    data.len(),
                    batch * stride
                )));
            }

            let effective = if adapter == ResolvedAdapter::YoloV8ChannelFirst && d2 == 6 && d1 != 6
            {
                ResolvedAdapter::YoloV10PostNms
            } else {
                adapter
            };

            let mut results = Vec::with_capacity(batch);
            for b in 0..batch {
                let slice = &data[b * stride..(b + 1) * stride];
                let meta = metas[b];
                let dets = match effective {
                    ResolvedAdapter::YoloV8ChannelFirst => decode_yolov8_chw(
                        slice,
                        d1,
                        d2,
                        meta,
                        conf_threshold,
                        iou_threshold,
                        labels,
                    )?,
                    ResolvedAdapter::YoloV8ChannelLast => decode_yolov8_hwc(
                        slice,
                        d1,
                        d2,
                        meta,
                        conf_threshold,
                        iou_threshold,
                        labels,
                    )?,
                    ResolvedAdapter::YoloV5 => {
                        decode_yolov5(slice, d1, d2, meta, conf_threshold, iou_threshold, labels)?
                    }
                    ResolvedAdapter::YoloV10PostNms => {
                        if d2 != 6 {
                            return Err(AppError::IncompatibleModel(format!(
                                "YOLOv10/Post-NMS expected 6 columns, got {d2}"
                            )));
                        }
                        decode_post_nms_single(slice, d1, meta, conf_threshold, labels)
                    }
                };
                results.push(dets);
            }
            Ok(results)
        }
        other => Err(AppError::IncompatibleModel(format!(
            "Unsupported runtime output tensor rank {other} ({shape:?})"
        ))),
    }
}

fn decode_yolov8_chw(
    slice: &[f32],
    channels: usize,
    anchors: usize,
    meta: LetterboxMeta,
    conf_threshold: f32,
    iou_threshold: f32,
    labels: &[String],
) -> Result<Vec<Detection>> {
    if channels < 5 {
        return Err(AppError::IncompatibleModel(format!(
            "YOLOv8/YOLO11 requires at least 5 channels (4 box + >=1 class), got {channels}"
        )));
    }
    let num_classes = channels - 4;
    let mut candidates = Vec::new();
    let dst_w = meta.dst_width as f32;
    let dst_h = meta.dst_height as f32;

    for a in 0..anchors {
        let mut best_score = 0.0_f32;
        let mut best_class = 0usize;
        for c in 0..num_classes {
            let score = slice[(4 + c) * anchors + a];
            if score > best_score {
                best_score = score;
                best_class = c;
            }
        }
        if !best_score.is_finite() || best_score < conf_threshold {
            continue;
        }
        let mut cx = slice[a];
        let mut cy = slice[anchors + a];
        let mut w = slice[2 * anchors + a];
        let mut h = slice[3 * anchors + a];
        if !(cx.is_finite() && cy.is_finite() && w.is_finite() && h.is_finite()) {
            continue;
        }
        if w <= 1.5 && h <= 1.5 && cx <= 1.5 && cy <= 1.5 {
            cx *= dst_w;
            cy *= dst_h;
            w *= dst_w;
            h *= dst_h;
        }
        let (x1, y1, x2, y2) =
            unletterbox_xyxy(cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5, meta);
        candidates.push(Detection {
            x1,
            y1,
            x2,
            y2,
            confidence: best_score,
            class_id: best_class,
            class_name: labels.get(best_class).cloned(),
        });
    }

    Ok(nms_per_class(candidates, iou_threshold))
}

fn decode_yolov8_hwc(
    slice: &[f32],
    anchors: usize,
    channels: usize,
    meta: LetterboxMeta,
    conf_threshold: f32,
    iou_threshold: f32,
    labels: &[String],
) -> Result<Vec<Detection>> {
    if channels < 5 {
        return Err(AppError::IncompatibleModel(format!(
            "Transposed YOLOv8/YOLO11 requires >=5 columns, got {channels}"
        )));
    }
    let num_classes = channels - 4;
    let mut candidates = Vec::new();
    let dst_w = meta.dst_width as f32;
    let dst_h = meta.dst_height as f32;

    for row in slice.chunks_exact(channels).take(anchors) {
        let mut best_score = 0.0_f32;
        let mut best_class = 0usize;
        for c in 0..num_classes {
            let score = row[4 + c];
            if score > best_score {
                best_score = score;
                best_class = c;
            }
        }
        if !best_score.is_finite() || best_score < conf_threshold {
            continue;
        }
        let (mut cx, mut cy, mut w, mut h) = (row[0], row[1], row[2], row[3]);
        if !(cx.is_finite() && cy.is_finite() && w.is_finite() && h.is_finite()) {
            continue;
        }
        if w <= 1.5 && h <= 1.5 && cx <= 1.5 && cy <= 1.5 {
            cx *= dst_w;
            cy *= dst_h;
            w *= dst_w;
            h *= dst_h;
        }
        let (x1, y1, x2, y2) =
            unletterbox_xyxy(cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5, meta);
        candidates.push(Detection {
            x1,
            y1,
            x2,
            y2,
            confidence: best_score,
            class_id: best_class,
            class_name: labels.get(best_class).cloned(),
        });
    }

    Ok(nms_per_class(candidates, iou_threshold))
}

fn decode_yolov5(
    slice: &[f32],
    anchors: usize,
    channels: usize,
    meta: LetterboxMeta,
    conf_threshold: f32,
    iou_threshold: f32,
    labels: &[String],
) -> Result<Vec<Detection>> {
    if channels < 6 {
        return Err(AppError::IncompatibleModel(format!(
            "YOLOv5 requires >=6 columns (4 box + objectness + >=1 class), got {channels}"
        )));
    }
    let num_classes = channels - 5;
    let mut candidates = Vec::new();
    let dst_w = meta.dst_width as f32;
    let dst_h = meta.dst_height as f32;

    for row in slice.chunks_exact(channels).take(anchors) {
        let obj = row[4];
        if !obj.is_finite() || obj < conf_threshold {
            continue;
        }
        let mut best_cls_score = 0.0_f32;
        let mut best_class = 0usize;
        for c in 0..num_classes {
            let s = row[5 + c];
            if s > best_cls_score {
                best_cls_score = s;
                best_class = c;
            }
        }
        let conf = obj * best_cls_score;
        if !conf.is_finite() || conf < conf_threshold {
            continue;
        }
        let (mut cx, mut cy, mut w, mut h) = (row[0], row[1], row[2], row[3]);
        if !(cx.is_finite() && cy.is_finite() && w.is_finite() && h.is_finite()) {
            continue;
        }
        if w <= 1.5 && h <= 1.5 && cx <= 1.5 && cy <= 1.5 {
            cx *= dst_w;
            cy *= dst_h;
            w *= dst_w;
            h *= dst_h;
        }
        let (x1, y1, x2, y2) =
            unletterbox_xyxy(cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5, meta);
        candidates.push(Detection {
            x1,
            y1,
            x2,
            y2,
            confidence: conf,
            class_id: best_class,
            class_name: labels.get(best_class).cloned(),
        });
    }

    Ok(nms_per_class(candidates, iou_threshold))
}

fn decode_post_nms_single(
    slice: &[f32],
    rows: usize,
    meta: LetterboxMeta,
    conf_threshold: f32,
    labels: &[String],
) -> Vec<Detection> {
    let mut kept = Vec::new();
    let dst_w = meta.dst_width as f32;
    let dst_h = meta.dst_height as f32;

    for row in slice.as_chunks::<6>().0.iter().take(rows) {
        let conf = row[4];
        if !conf.is_finite() || conf < conf_threshold {
            continue;
        }
        let cls_raw = row[5];
        if !cls_raw.is_finite() || cls_raw < 0.0 {
            continue;
        }
        let class_id = cls_raw.round() as usize;
        let (mut x1, mut y1, mut x2, mut y2) = (row[0], row[1], row[2], row[3]);
        if !(x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite()) {
            continue;
        }
        if x2 <= 1.5 && y2 <= 1.5 && x1 >= 0.0 && y1 >= 0.0 {
            x1 *= dst_w;
            y1 *= dst_h;
            x2 *= dst_w;
            y2 *= dst_h;
        }
        let (ux1, uy1, ux2, uy2) = unletterbox_xyxy(x1, y1, x2, y2, meta);
        kept.push(Detection {
            x1: ux1,
            y1: uy1,
            x2: ux2,
            y2: uy2,
            confidence: conf,
            class_id,
            class_name: labels.get(class_id).cloned(),
        });
    }

    kept.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    kept
}

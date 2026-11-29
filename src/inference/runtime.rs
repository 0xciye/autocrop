use std::path::Path;
use std::time::Instant;

use half::f16;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{Tensor, TensorElementType, ValueType};

use crate::config::AiFilterConfig;
use crate::error::{AppError, Result};
use crate::inference::adapters::{decode_batch_output, resolve_adapter};
use crate::inference::model::{
    InputPrecision, ModelInfo, load_labels_file, parse_onnx_metadata_names,
};
use crate::inference::postprocess::Detection;
use crate::inference::preprocess::{LetterboxMeta, f32_slice_to_f16, preprocess_rgb24_nchw_f32};
use crate::inference::provider::{
    build_provider_plan, get_or_init_environment, probe_hardware_providers,
};

pub struct InferenceEngine {
    session: Session,
    info: ModelInfo,
    config: AiFilterConfig,
    scratch_f32: Vec<f32>,
    scratch_f16: Vec<f16>,
}

impl InferenceEngine {
    pub fn load(config: &AiFilterConfig) -> Result<Self> {
        let model_path = config
            .model_path
            .as_ref()
            .ok_or_else(|| AppError::Config("No ONNX model path configured".to_string()))?;
        Self::load_from_path(model_path, config)
    }

    pub fn load_from_path(model_path: &Path, config: &AiFilterConfig) -> Result<Self> {
        if !model_path.is_file() {
            return Err(AppError::ModelLoad {
                path: model_path.to_path_buf(),
                message: "Model file does not exist".to_string(),
            });
        }

        let explicit_dll = config.onnxruntime_dll_path.as_deref();
        let (env, _dll_path) = get_or_init_environment(explicit_dll)?;
        let availability = probe_hardware_providers(explicit_dll);

        match Self::try_load_with_provider(model_path, config, &env, &availability, config.provider)
        {
            Ok(engine) => Ok(engine),
            Err(gpu_err) if config.provider != crate::config::ExecutionProviderChoice::Cpu => {
                // Safe fallback to CPU if a GPU Execution Provider fails during model load or warm-up.
                tracing::warn!(
                    error = %gpu_err,
                    provider = ?config.provider,
                    "GPU Execution Provider failed; falling back to CPU"
                );
                let mut fallback = Self::try_load_with_provider(
                    model_path,
                    config,
                    &env,
                    &availability,
                    crate::config::ExecutionProviderChoice::Cpu,
                )?;
                fallback.info.active_provider =
                    format!("CPU (fallback from {})", config.provider.display_name());
                Ok(fallback)
            }
            Err(err) => Err(err),
        }
    }

    fn try_load_with_provider(
        model_path: &Path,
        config: &AiFilterConfig,
        env: &std::sync::Arc<ort::environment::Environment>,
        availability: &crate::inference::provider::ProviderAvailability,
        choice: crate::config::ExecutionProviderChoice,
    ) -> Result<Self> {
        let plan = build_provider_plan(choice, config.gpu_device_id, availability);

        let mut builder = Session::builder(env)
            .map_err(|e| AppError::ModelLoad {
                path: model_path.to_path_buf(),
                message: format!("Session builder creation failed: {e}"),
            })?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| AppError::ModelLoad {
                path: model_path.to_path_buf(),
                message: format!("Failed to set optimization level: {e}"),
            })?;

        if plan.requires_sequential_execution {
            // DirectML requires sequential execution and disabled memory pattern for stability.
            builder = builder
                .with_parallel_execution(false)
                .map_err(|e| AppError::ModelLoad {
                    path: model_path.to_path_buf(),
                    message: format!("Failed to configure DirectML sequential execution: {e}"),
                })?
                .with_memory_pattern(false)
                .map_err(|e| AppError::ModelLoad {
                    path: model_path.to_path_buf(),
                    message: format!("Failed to configure DirectML memory pattern: {e}"),
                })?;
        } else if config.intra_op_threads > 0 {
            builder = builder
                .with_intra_threads(config.intra_op_threads)
                .map_err(|e| AppError::ModelLoad {
                    path: model_path.to_path_buf(),
                    message: format!("Failed to set intra-op threads: {e}"),
                })?;
        }

        builder = builder
            .with_execution_providers(plan.dispatches)
            .map_err(|e| AppError::ModelLoad {
                path: model_path.to_path_buf(),
                message: format!("Failed to register execution providers: {e}"),
            })?;

        let session = builder
            .commit_from_file(model_path)
            .map_err(|e| AppError::ModelLoad {
                path: model_path.to_path_buf(),
                message: format!("ONNX model load failed: {e}"),
            })?;

        let info = inspect_session(&session, model_path, config, plan.selected_label)?;
        let mut engine = Self {
            session,
            info,
            config: config.clone(),
            scratch_f32: Vec::new(),
            scratch_f16: Vec::new(),
        };

        let warmup_ms = engine.warm_up()?;
        engine.info.warmup_latency_ms = warmup_ms;
        Ok(engine)
    }

    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    pub fn effective_batch_size(&self, requested: usize) -> usize {
        if self.info.dynamic_batch {
            requested.clamp(1, 64)
        } else {
            self.info.static_batch_size.max(1)
        }
    }

    pub fn warm_up(&mut self) -> Result<f64> {
        let b = if self.info.dynamic_batch {
            1
        } else {
            self.info.static_batch_size.max(1)
        };
        let w = self.info.input_width as usize;
        let h = self.info.input_height as usize;
        let elem_count = b * 3 * h * w;
        self.scratch_f32.resize(elem_count, 0.0);
        self.scratch_f32[..elem_count].fill(0.0);

        let start = Instant::now();
        let (_out_shape, _out_data) = self.run_raw_batch(b)?;
        Ok(start.elapsed().as_secs_f64() * 1000.0)
    }

    pub fn infer_single(
        &mut self,
        rgb24: &[u8],
        width: u32,
        height: u32,
        conf_threshold: f32,
        iou_threshold: f32,
    ) -> Result<Vec<Detection>> {
        let mut batch =
            self.infer_batch(&[(rgb24, width, height)], conf_threshold, iou_threshold)?;
        Ok(batch.pop().unwrap_or_default())
    }

    pub fn infer_batch(
        &mut self,
        images: &[(&[u8], u32, u32)],
        conf_threshold: f32,
        iou_threshold: f32,
    ) -> Result<Vec<Vec<Detection>>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }

        let max_batch = self.effective_batch_size(self.config.batch_size);
        let mut all_results = Vec::with_capacity(images.len());

        for chunk in images.chunks(max_batch) {
            let chunk_len = chunk.len();
            let run_batch = if self.info.dynamic_batch {
                chunk_len
            } else {
                self.info.static_batch_size.max(1)
            };

            let dst_w = self.info.input_width;
            let dst_h = self.info.input_height;
            let single_elems = 3 * (dst_w as usize) * (dst_h as usize);
            let total_elems = run_batch * single_elems;
            self.scratch_f32.resize(total_elems, 0.0);

            let mut metas = Vec::with_capacity(run_batch);
            for (idx, &(rgb, w, h)) in chunk.iter().enumerate() {
                let dst_slice = &mut self.scratch_f32[idx * single_elems..(idx + 1) * single_elems];
                let meta = preprocess_rgb24_nchw_f32(
                    rgb,
                    w,
                    h,
                    dst_w,
                    dst_h,
                    self.config.color_order,
                    dst_slice,
                );
                metas.push(meta);
            }

            // Pad trailing slots for static-batch models and discard padded outputs below.
            for idx in chunk_len..run_batch {
                self.scratch_f32[idx * single_elems..(idx + 1) * single_elems].fill(0.0);
                metas.push(LetterboxMeta::compute(dst_w, dst_h, dst_w, dst_h));
            }

            let (out_shape, out_data) = self.run_raw_batch(run_batch)?;
            let mut decoded = decode_batch_output(
                self.info.adapter,
                &out_data,
                &out_shape,
                &metas,
                conf_threshold,
                iou_threshold,
                &self.info.labels,
            )?;
            decoded.truncate(chunk_len);
            all_results.extend(decoded);
        }

        Ok(all_results)
    }

    fn run_raw_batch(&mut self, batch_size: usize) -> Result<(Vec<usize>, Vec<f32>)> {
        let shape = [
            batch_size,
            3,
            self.info.input_height as usize,
            self.info.input_width as usize,
        ];
        let total_elems = shape.iter().product::<usize>();

        let outputs = match self.info.input_precision {
            InputPrecision::Fp32 => {
                let slice = self.scratch_f32[..total_elems].to_vec();
                let tensor = Tensor::from_array((shape, slice)).map_err(|e| {
                    AppError::Inference(format!("Failed to build FP32 tensor: {e}"))
                })?;
                let inputs = ort::inputs![self.info.input_name.as_str() => tensor];
                self.session
                    .run(inputs)
                    .map_err(|e| AppError::Inference(format!("ONNX inference failed: {e}")))?
            }
            InputPrecision::Fp16 => {
                f32_slice_to_f16(&self.scratch_f32[..total_elems], &mut self.scratch_f16);
                let slice = self.scratch_f16[..total_elems].to_vec();
                let tensor = Tensor::from_array((shape, slice)).map_err(|e| {
                    AppError::Inference(format!("Failed to build FP16 tensor: {e}"))
                })?;
                let inputs = ort::inputs![self.info.input_name.as_str() => tensor];
                self.session
                    .run(inputs)
                    .map_err(|e| AppError::Inference(format!("ONNX FP16 inference failed: {e}")))?
            }
        };

        let out_val = &outputs[self.info.output_name.as_str()];
        match self.info.output_precision {
            InputPrecision::Fp32 => {
                let (out_shape, data) = out_val.try_extract_tensor::<f32>().map_err(|e| {
                    AppError::Inference(format!("Failed to extract FP32 output tensor: {e}"))
                })?;
                let dims: Vec<usize> = out_shape.iter().map(|&d| d.max(0) as usize).collect();
                Ok((dims, data.to_vec()))
            }
            InputPrecision::Fp16 => {
                let (out_shape, data) = out_val.try_extract_tensor::<f16>().map_err(|e| {
                    AppError::Inference(format!("Failed to extract FP16 output tensor: {e}"))
                })?;
                let dims: Vec<usize> = out_shape.iter().map(|&d| d.max(0) as usize).collect();
                let f32_data: Vec<f32> = data.iter().map(|v| v.to_f32()).collect();
                Ok((dims, f32_data))
            }
        }
    }
}

fn inspect_session(
    session: &Session,
    model_path: &Path,
    config: &AiFilterConfig,
    active_provider: String,
) -> Result<ModelInfo> {
    let inputs = session.inputs();
    let outputs = session.outputs();

    let first_in = inputs.first().ok_or_else(|| {
        AppError::IncompatibleModel("ONNX model defines no input tensors".to_string())
    })?;
    let first_out = outputs.first().ok_or_else(|| {
        AppError::IncompatibleModel("ONNX model defines no output tensors".to_string())
    })?;

    let (input_precision, input_shape) = extract_tensor_spec(first_in.dtype(), "input")?;
    let (output_precision, output_shape) = extract_tensor_spec(first_out.dtype(), "output")?;

    if input_shape.len() != 4 {
        return Err(AppError::IncompatibleModel(format!(
            "Expected 4D image input tensor [B, 3, H, W], got {input_shape:?}"
        )));
    }
    if input_shape[1] > 0 && input_shape[1] != 3 {
        return Err(AppError::IncompatibleModel(format!(
            "Expected 3-channel NCHW input tensor [B, 3, H, W], got {input_shape:?}"
        )));
    }

    let dynamic_batch = input_shape[0] <= 0;
    let static_batch_size = if dynamic_batch {
        1
    } else {
        input_shape[0] as usize
    };
    let input_height = if input_shape[2] > 0 {
        input_shape[2] as u32
    } else {
        config.input_height.max(32)
    };
    let input_width = if input_shape[3] > 0 {
        input_shape[3] as u32
    } else {
        config.input_width.max(32)
    };

    let adapter = resolve_adapter(config.architecture, &output_shape)?;

    let mut labels = if let Some(lbl_path) = config.labels_path.as_ref() {
        load_labels_file(lbl_path)?
    } else {
        Vec::new()
    };

    if labels.is_empty()
        && let Ok(meta) = session.metadata()
    {
        for key in ["names", "classes", "labels", "class_names"] {
            if let Some(raw_names) = meta.custom(key) {
                let parsed = parse_onnx_metadata_names(&raw_names);
                if !parsed.is_empty() {
                    labels = parsed;
                    break;
                }
            }
        }
    }

    // If model has no embedded class names, infer class count from output tensor shape so UI still renders clickable chips.
    if labels.is_empty() && output_shape.len() == 3 {
        let inferred_count = match adapter {
            crate::inference::adapters::ResolvedAdapter::YoloV8ChannelFirst
                if output_shape[1] > 4 =>
            {
                (output_shape[1] - 4) as usize
            }
            crate::inference::adapters::ResolvedAdapter::YoloV8ChannelLast
                if output_shape[2] > 4 =>
            {
                (output_shape[2] - 4) as usize
            }
            crate::inference::adapters::ResolvedAdapter::YoloV5 if output_shape[2] > 5 => {
                (output_shape[2] - 5) as usize
            }
            _ => 0,
        };
        if (1..=512).contains(&inferred_count) {
            labels = (0..inferred_count).map(|i| format!("class_{i}")).collect();
        }
    }

    Ok(ModelInfo {
        path: model_path.to_path_buf(),
        input_name: first_in.name().to_string(),
        output_name: first_out.name().to_string(),
        input_shape,
        output_shape,
        input_width,
        input_height,
        input_precision,
        output_precision,
        dynamic_batch,
        static_batch_size,
        adapter,
        labels,
        active_provider,
        warmup_latency_ms: 0.0,
    })
}

fn extract_tensor_spec(vt: &ValueType, role: &str) -> Result<(InputPrecision, Vec<i64>)> {
    match vt {
        ValueType::Tensor { ty, shape, .. } => {
            let precision = match ty {
                TensorElementType::Float32 => InputPrecision::Fp32,
                TensorElementType::Float16 => InputPrecision::Fp16,
                other => {
                    return Err(AppError::IncompatibleModel(format!(
                        "Unsupported {role} tensor dtype {other:?} (only Float32 and Float16 are supported)"
                    )));
                }
            };
            let dims: Vec<i64> = shape.iter().copied().collect();
            Ok((precision, dims))
        }
        other => Err(AppError::IncompatibleModel(format!(
            "Unsupported non-tensor {role} value type: {other:?}"
        ))),
    }
}

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use ort::environment::Environment;
use ort::ep::{self, ExecutionProvider, ExecutionProviderDispatch};
use parking_lot::Mutex;

use crate::config::ExecutionProviderChoice;
use crate::error::{AppError, Result};
use crate::graphics::device::{GpuAdapterInfo, enumerate_gpu_adapters};

#[derive(Debug, Clone)]
pub struct ProviderAvailability {
    pub runtime_loaded: bool,
    pub runtime_dll_path: Option<PathBuf>,
    pub runtime_error: Option<String>,
    pub directml: bool,
    pub cuda: bool,
    pub tensorrt: bool,
    pub openvino: bool,
    pub cpu: bool,
    pub gpus: Vec<GpuAdapterInfo>,
}

struct RuntimeState {
    env: Arc<Environment>,
    dll_path: PathBuf,
}

static GLOBAL_RUNTIME: OnceLock<Mutex<Option<RuntimeState>>> = OnceLock::new();

pub fn discover_onnxruntime_dll(explicit_path: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit_path
        && p.is_file()
    {
        return Some(p.to_path_buf());
    }

    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Some(p);
        }
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        for candidate in [
            dir.join("onnxruntime.dll"),
            dir.join("libs").join("onnxruntime.dll"),
        ] {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    [
        PathBuf::from("onnxruntime.dll"),
        PathBuf::from("libs").join("onnxruntime.dll"),
        PathBuf::from(r"C:\Windows\System32\onnxruntime.dll"),
    ]
    .into_iter()
    .find(|candidate| candidate.is_file())
}

pub fn get_or_init_environment(explicit_dll: Option<&Path>) -> Result<(Arc<Environment>, PathBuf)> {
    let lock = GLOBAL_RUNTIME.get_or_init(|| Mutex::new(None));
    let mut guard = lock.lock();
    if let Some(state) = guard.as_ref() {
        return Ok((Arc::clone(&state.env), state.dll_path.clone()));
    }

    let dll_path = discover_onnxruntime_dll(explicit_dll).ok_or_else(|| {
        AppError::RuntimeUnavailable(
            "onnxruntime.dll not found. Place onnxruntime.dll next to autocrop.exe or set its path in Settings."
                .to_string(),
        )
    })?;

    let builder = ort::init_from(&dll_path).map_err(|e| {
        AppError::RuntimeUnavailable(format!(
            "Failed to load ONNX Runtime library at {}: {e}",
            dll_path.display()
        ))
    })?;

    let env = builder.with_name("autocrop").build().map_err(|e| {
        AppError::RuntimeUnavailable(format!(
            "Failed to initialize ONNX Runtime environment: {e}"
        ))
    })?;

    let env = Arc::new(env);
    *guard = Some(RuntimeState {
        env: Arc::clone(&env),
        dll_path: dll_path.clone(),
    });
    Ok((env, dll_path))
}

pub fn probe_hardware_providers(explicit_dll: Option<&Path>) -> ProviderAvailability {
    let gpus = enumerate_gpu_adapters();
    match get_or_init_environment(explicit_dll) {
        Ok((_, dll_path)) => {
            let directml = ep::DirectML::is_available().unwrap_or(false);
            let cuda = ep::CUDA::is_available().unwrap_or(false);
            let tensorrt = ep::TensorRT::is_available().unwrap_or(false);
            let openvino = ep::OpenVINO::is_available().unwrap_or(false);
            ProviderAvailability {
                runtime_loaded: true,
                runtime_dll_path: Some(dll_path),
                runtime_error: None,
                directml,
                cuda,
                tensorrt,
                openvino,
                cpu: true,
                gpus,
            }
        }
        Err(err) => ProviderAvailability {
            runtime_loaded: false,
            runtime_dll_path: None,
            runtime_error: Some(err.to_string()),
            directml: false,
            cuda: false,
            tensorrt: false,
            openvino: false,
            cpu: false,
            gpus,
        },
    }
}

pub struct BuiltProviderPlan {
    pub dispatches: Vec<ExecutionProviderDispatch>,
    pub selected_label: String,
    pub requires_sequential_execution: bool,
}

pub fn build_provider_plan(
    choice: ExecutionProviderChoice,
    device_id: i32,
    availability: &ProviderAvailability,
) -> BuiltProviderPlan {
    let mut dispatches = Vec::new();
    let mut selected_label = "CPU".to_string();
    let mut requires_sequential = false;

    match choice {
        ExecutionProviderChoice::Cpu => {
            dispatches.push(ep::CPU::default().build());
        }
        ExecutionProviderChoice::DirectMl => {
            if availability.directml {
                dispatches.push(ep::DirectML::default().with_device_id(device_id).build());
                selected_label = format!("DirectML (GPU #{device_id})");
                requires_sequential = true;
            } else {
                selected_label = "CPU (DirectML fallback)".to_string();
            }
            dispatches.push(ep::CPU::default().build());
        }
        ExecutionProviderChoice::Cuda => {
            if availability.cuda {
                dispatches.push(ep::CUDA::default().with_device_id(device_id).build());
                selected_label = format!("CUDA (GPU #{device_id})");
            } else {
                selected_label = "CPU (CUDA fallback)".to_string();
            }
            dispatches.push(ep::CPU::default().build());
        }
        ExecutionProviderChoice::TensorRt => {
            if availability.tensorrt {
                dispatches.push(ep::TensorRT::default().with_device_id(device_id).build());
                selected_label = format!("TensorRT (GPU #{device_id})");
            }
            if availability.cuda {
                dispatches.push(ep::CUDA::default().with_device_id(device_id).build());
                if !availability.tensorrt {
                    selected_label = format!("CUDA (TensorRT fallback, GPU #{device_id})");
                }
            } else if !availability.tensorrt {
                selected_label = "CPU (TensorRT fallback)".to_string();
            }
            dispatches.push(ep::CPU::default().build());
        }
        ExecutionProviderChoice::OpenVino => {
            if availability.openvino {
                dispatches.push(ep::OpenVINO::default().build());
                selected_label = "OpenVINO".to_string();
            } else {
                selected_label = "CPU (OpenVINO fallback)".to_string();
            }
            dispatches.push(ep::CPU::default().build());
        }
        ExecutionProviderChoice::Auto => {
            if availability.cuda {
                dispatches.push(ep::CUDA::default().with_device_id(device_id).build());
                selected_label = format!("CUDA (Auto, GPU #{device_id})");
            } else if availability.directml {
                dispatches.push(ep::DirectML::default().with_device_id(device_id).build());
                selected_label = format!("DirectML (Auto, GPU #{device_id})");
                requires_sequential = true;
            } else if availability.openvino {
                dispatches.push(ep::OpenVINO::default().build());
                selected_label = "OpenVINO (Auto)".to_string();
            } else {
                selected_label = "CPU (Auto)".to_string();
            }
            dispatches.push(ep::CPU::default().build());
        }
    }

    BuiltProviderPlan {
        dispatches,
        selected_label,
        requires_sequential_execution: requires_sequential,
    }
}

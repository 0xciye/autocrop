use std::cell::RefCell;
use std::path::PathBuf;
use std::process::Command;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use slint::{ComponentHandle, ModelRc, SharedString, Timer, TimerMode, VecModel};

use crate::capture::hotkey::GlobalHotkeyListener;
use crate::capture::monitor::{MonitorInfo, enumerate_monitors, select_monitor};
use crate::config::{
    AppConfig, ColorChannelOrder, ExecutionProviderChoice, ModelArchitecture, PngCompressionLevel,
    PngEncoderBackend, StopFlushPolicy, ThemeMode,
};
use crate::filtering::batch::{BatchFilterRequest, BatchFilterRunner, BatchRunState};
use crate::graphics::crop::CenterCropRect;
use crate::graphics::device::{GpuAdapterInfo, enumerate_gpu_adapters};
use crate::inference::provider::probe_hardware_providers;
use crate::inference::runtime::InferenceEngine;
use crate::pipeline::{CapturePipeline, LivePreviewStream, PipelineNotice, PreviewSnapshot};
use crate::telemetry::{PipelineMetrics, SystemTelemetry};
use crate::ui::file_dialog::{pick_file, pick_folder};
use crate::ui::{ClassChipItem, MainWindow, Theme, build_preview_image};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppMode {
    Full,
    CaptureOnly,
}

struct AppState {
    mode: AppMode,
    config: AppConfig,
    config_path: PathBuf,
    monitors: Vec<MonitorInfo>,
    gpus: Vec<GpuAdapterInfo>,
    loaded_labels: Vec<String>,
    pipeline: Option<CapturePipeline>,
    idle_preview: Option<LivePreviewStream>,
    metrics: Arc<PipelineMetrics>,
    preview: Arc<Mutex<Option<PreviewSnapshot>>>,
    last_preview_seq: u64,
    system_telemetry: SystemTelemetry,
    batch_runner: BatchFilterRunner,
    hotkey_listener: Option<GlobalHotkeyListener>,
}

pub fn run_desktop_app(mode: AppMode) -> crate::error::Result<()> {
    let config_path = AppConfig::default_config_path();
    let mut config = AppConfig::load_from_path(&config_path).unwrap_or_default();
    if config.batch.folder_path.is_none() {
        config.batch.folder_path = Some(config.capture.output_dir.clone());
    }
    let monitors = enumerate_monitors().unwrap_or_default();
    let gpus = enumerate_gpu_adapters();

    let metrics = Arc::new(PipelineMetrics::new(config.performance.frame_queue_size));
    let preview = Arc::new(Mutex::new(None));
    let system_telemetry = SystemTelemetry::new(config.performance.preferred_gpu_index as u32);

    let state = Rc::new(RefCell::new(AppState {
        mode,
        config,
        config_path,
        monitors,
        gpus,
        loaded_labels: Vec::new(),
        pipeline: None,
        idle_preview: None,
        metrics,
        preview,
        last_preview_seq: 0,
        system_telemetry,
        batch_runner: BatchFilterRunner::new(),
        hotkey_listener: None,
    }));

    let window = MainWindow::new()
        .map_err(|e| crate::error::AppError::Config(format!("Failed to initialize UI: {e}")))?;

    window.set_capture_only_mode(mode == AppMode::CaptureOnly);
    sync_state_to_ui(&window, &state.borrow());
    restart_idle_preview(&mut state.borrow_mut());
    if mode == AppMode::Full {
        refresh_hardware_probe(&window, &state.borrow());
    }
    bind_global_hotkeys(&window, &state);
    wire_callbacks(&window, &state);

    // Auto-inspect any saved model on startup in Full mode so clickable class chips are ready immediately.
    if mode == AppMode::Full
        && state
            .borrow()
            .config
            .ai
            .model_path
            .as_ref()
            .is_some_and(|p| p.is_file())
    {
        trigger_model_inspect(&window, &state);
    }

    let poll_timer = Timer::default();
    {
        let weak_win = window.as_weak();
        let st = Rc::clone(&state);
        poll_timer.start(TimerMode::Repeated, Duration::from_millis(120), move || {
            let Some(win) = weak_win.upgrade() else {
                return;
            };
            tick_ui_updates(&win, &mut st.borrow_mut());
        });
    }

    let run_res = window.run();
    poll_timer.stop();

    // Graceful shutdown: stop hotkey, idle preview, capture pipeline, batch worker, and persist config.
    {
        let mut st = state.borrow_mut();
        st.hotkey_listener = None;
        if let Some(mut idle) = st.idle_preview.take() {
            idle.stop();
        }
        let policy = st.config.capture.stop_flush_policy;
        if let Some(mut pipe) = st.pipeline.take() {
            pipe.stop(policy);
        }
        st.batch_runner.cancel();
        let _ = st.config.save_to_path(&st.config_path);
    }

    run_res.map_err(|e| crate::error::AppError::Config(format!("UI event loop error: {e}")))
}

fn wire_callbacks(window: &MainWindow, state: &Rc<RefCell<AppState>>) {
    // Capture ON/OFF toggle
    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_toggle_capture(move || {
            if let Some(win) = weak.upgrade() {
                toggle_capture_action(&win, &mut st.borrow_mut());
            }
        });
    }

    // Theme toggle
    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_toggle_theme(move || {
            if let Some(win) = weak.upgrade() {
                let mut s = st.borrow_mut();
                let is_dark = win.get_dark_mode();
                win.global::<Theme>().set_dark(is_dark);
                s.config.theme = if is_dark {
                    ThemeMode::Dark
                } else {
                    ThemeMode::Light
                };
                let _ = s.config.save_to_path(&s.config_path);
            }
        });
    }

    // Monitor selection & refresh
    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_monitor_selected(move |idx| {
            if let Some(win) = weak.upgrade() {
                let mut s = st.borrow_mut();
                if let Some(m) = s.monitors.get(idx as usize) {
                    s.config.capture.monitor_id = Some(m.id.clone());
                }
                update_crop_validation_and_overlay(&win, &s);
                restart_idle_preview(&mut s);
                let _ = s.config.save_to_path(&s.config_path);
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_refresh_monitors(move || {
            if let Some(win) = weak.upgrade() {
                let mut s = st.borrow_mut();
                match enumerate_monitors() {
                    Ok(list) => {
                        s.monitors = list;
                        sync_monitors_to_ui(&win, &s);
                        update_crop_validation_and_overlay(&win, &s);
                        restart_idle_preview(&mut s);
                        set_banner(
                            &win,
                            "info",
                            &format!("Detected {} display monitor(s).", s.monitors.len()),
                        );
                    }
                    Err(err) => set_banner(&win, "danger", &err.to_string()),
                }
            }
        });
    }

    // Crop size presets, custom input & live capture region overlay
    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_select_crop_preset(move |size| {
            if let Some(win) = weak.upgrade() {
                let mut s = st.borrow_mut();
                let sz = size.max(16) as u32;
                s.config.capture.crop_size = sz;
                win.set_crop_size(sz as i32);
                win.set_custom_crop_text(SharedString::from(sz.to_string()));
                update_crop_validation_and_overlay(&win, &s);
                restart_idle_preview(&mut s);
                let _ = s.config.save_to_path(&s.config_path);
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_apply_custom_crop(move |raw| {
            if let Some(win) = weak.upgrade() {
                let mut s = st.borrow_mut();
                match raw.trim().parse::<u32>() {
                    Ok(val) => {
                        s.config.capture.crop_size = val;
                        win.set_crop_size(val as i32);
                        update_crop_validation_and_overlay(&win, &s);
                        restart_idle_preview(&mut s);
                        let _ = s.config.save_to_path(&s.config_path);
                    }
                    Err(_) => {
                        win.set_crop_validation_error(SharedString::from(
                            "Crop Size must be a positive integer in physical pixels.",
                        ));
                    }
                }
            }
        });
    }

    // FPS presets & synced FPS / Interval inputs
    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_select_fps_preset(move |fps| {
            if let Some(win) = weak.upgrade() {
                let mut s = st.borrow_mut();
                s.config.capture.set_fps(fps as f64);
                sync_rate_to_ui(&win, &s);
                let _ = s.config.save_to_path(&s.config_path);
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_apply_fps(move |raw| {
            if let Some(win) = weak.upgrade()
                && let Ok(fps) = raw.trim().parse::<f64>()
                && fps > 0.0
                && fps <= 240.0
            {
                let mut s = st.borrow_mut();
                s.config.capture.set_fps(fps);
                win.set_interval_ms_text(SharedString::from(format_compact_num(
                    s.config.capture.capture_interval_ms,
                )));
                win.set_active_fps_preset(match_fps_preset(s.config.capture.target_fps));
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_apply_interval_ms(move |raw| {
            if let Some(win) = weak.upgrade()
                && let Ok(ms) = raw.trim().parse::<f64>()
                && (4.16..=10_000.0).contains(&ms)
            {
                let mut s = st.borrow_mut();
                s.config.capture.set_interval_ms(ms);
                win.set_fps_text(SharedString::from(format_compact_num(
                    s.config.capture.target_fps,
                )));
                win.set_active_fps_preset(match_fps_preset(s.config.capture.target_fps));
            }
        });
    }

    // Output directory browse & open
    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_browse_output_dir(move || {
            if let Some(win) = weak.upgrade() {
                let start = st.borrow().config.capture.output_dir.clone();
                let picked = pick_folder(
                    "Select Output Folder for PNG Captures",
                    if start.exists() { Some(&start) } else { None },
                );
                if let Some(dir) = picked {
                    let mut s = st.borrow_mut();
                    let prev_out = s.config.capture.output_dir.clone();
                    s.config.capture.output_dir = dir.clone();
                    win.set_output_dir(SharedString::from(dir.display().to_string()));
                    // Keep Dataset folder synced if it was still pointing to the previous output dir.
                    if s.config.batch.folder_path.is_none()
                        || s.config.batch.folder_path.as_ref() == Some(&prev_out)
                    {
                        s.config.batch.folder_path = Some(dir.clone());
                        win.set_batch_folder(SharedString::from(dir.display().to_string()));
                    }
                    let _ = s.config.save_to_path(&s.config_path);
                }
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_open_output_dir(move || {
            if let Some(win) = weak.upgrade() {
                let dir = st.borrow().config.capture.output_dir.clone();
                let _ = std::fs::create_dir_all(&dir);
                if let Err(err) = Command::new("explorer.exe").arg(&dir).spawn() {
                    set_banner(&win, "danger", &format!("Could not open folder: {err}"));
                }
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_capture_options_changed(move || {
            if let Some(win) = weak.upgrade() {
                let mut s = st.borrow_mut();
                s.config.capture.include_cursor = win.get_include_cursor();
                s.config.capture.skip_duplicate_frames = win.get_skip_duplicates();
                if let Ok(max_saved) = win.get_max_saved_text().trim().parse::<u64>() {
                    s.config.capture.max_saved_images = max_saved;
                }
                s.config.capture.stop_flush_policy = if win.get_stop_flush_idx() == 1 {
                    StopFlushPolicy::DiscardQueued
                } else {
                    StopFlushPolicy::DrainQueued
                };
                let _ = s.config.save_to_path(&s.config_path);
            }
        });
    }

    // AI Filter callbacks: selecting a model automatically inspects it & loads clickable classes!
    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_browse_model_file(move || {
            if let Some(win) = weak.upgrade() {
                let picked = pick_file(
                    "Select ONNX Object Detection Model",
                    "ONNX Model (*.onnx)",
                    "*.onnx",
                );
                if let Some(path) = picked {
                    {
                        let mut s = st.borrow_mut();
                        s.config.ai.model_path = Some(path.clone());
                        s.config.ai.enabled = true;
                        s.config.ai.allowed_classes.clear();
                        s.loaded_labels.clear();
                        win.set_ai_enabled(true);
                        win.set_model_path(SharedString::from(path.display().to_string()));
                        sync_class_chips_to_ui(&win, &s);
                        let _ = s.config.save_to_path(&s.config_path);
                    }
                    trigger_model_inspect(&win, &st);
                }
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_browse_labels_file(move || {
            if let Some(win) = weak.upgrade() {
                let picked = pick_file(
                    "Select Class Labels File",
                    "Labels File (*.txt;*.json;*.yaml;*.yml)",
                    "*.txt;*.json;*.yaml;*.yml",
                );
                if let Some(path) = picked {
                    let mut s = st.borrow_mut();
                    s.config.ai.labels_path = Some(path.clone());
                    win.set_labels_path(SharedString::from(path.display().to_string()));
                    if let Ok(labels) = crate::inference::model::load_labels_file(&path) {
                        s.loaded_labels = labels;
                        sync_class_chips_to_ui(&win, &s);
                    }
                    let _ = s.config.save_to_path(&s.config_path);
                }
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_toggle_class_filter(move |class_id| {
            if let Some(win) = weak.upgrade() {
                let mut s = st.borrow_mut();
                let cid = class_id.max(0) as usize;
                if let Some(pos) = s.config.ai.allowed_classes.iter().position(|&c| c == cid) {
                    s.config.ai.allowed_classes.remove(pos);
                } else {
                    s.config.ai.allowed_classes.push(cid);
                    s.config.ai.allowed_classes.sort_unstable();
                }
                sync_class_chips_to_ui(&win, &s);
                let _ = s.config.save_to_path(&s.config_path);
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_select_all_classes(move || {
            if let Some(win) = weak.upgrade() {
                let mut s = st.borrow_mut();
                s.config.ai.allowed_classes = (0..s.loaded_labels.len()).collect();
                sync_class_chips_to_ui(&win, &s);
                let _ = s.config.save_to_path(&s.config_path);
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_clear_class_filter(move || {
            if let Some(win) = weak.upgrade() {
                let mut s = st.borrow_mut();
                s.config.ai.allowed_classes.clear();
                sync_class_chips_to_ui(&win, &s);
                let _ = s.config.save_to_path(&s.config_path);
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_ai_settings_changed(move || {
            if let Some(win) = weak.upgrade() {
                let mut s = st.borrow_mut();
                pull_ai_config_from_ui(&win, &mut s);
                let _ = s.config.save_to_path(&s.config_path);
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_inspect_model(move || {
            if let Some(win) = weak.upgrade() {
                trigger_model_inspect(&win, &st);
            }
        });
    }

    // Batch Dataset Filtering callbacks
    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_browse_batch_folder(move || {
            if let Some(win) = weak.upgrade() {
                let picked = pick_folder("Select PNG Dataset Folder", None);
                if let Some(dir) = picked {
                    let mut s = st.borrow_mut();
                    s.config.batch.folder_path = Some(dir.clone());
                    win.set_batch_folder(SharedString::from(dir.display().to_string()));
                    let include_sub = s.config.batch.include_subfolders;
                    match s.batch_runner.scan_only(&dir, include_sub) {
                        Ok((count, _)) => {
                            win.set_batch_total(SharedString::from(count.to_string()));
                            win.set_batch_status_text(SharedString::from(
                                s.batch_runner.snapshot().last_message,
                            ));
                        }
                        Err(err) => set_banner(&win, "danger", &err.to_string()),
                    }
                    let _ = s.config.save_to_path(&s.config_path);
                }
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_open_batch_folder(move || {
            if let Some(win) = weak.upgrade()
                && let Some(dir) = st.borrow().config.batch.folder_path.clone()
                && let Err(err) = Command::new("explorer.exe").arg(&dir).spawn()
            {
                set_banner(
                    &win,
                    "danger",
                    &format!("Could not open dataset folder: {err}"),
                );
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_scan_batch_folder(move || {
            if let Some(win) = weak.upgrade() {
                let s = st.borrow();
                if let Some(dir) = s.config.batch.folder_path.as_ref() {
                    match s
                        .batch_runner
                        .scan_only(dir, s.config.batch.include_subfolders)
                    {
                        Ok(_) => {
                            let snap = s.batch_runner.snapshot();
                            sync_batch_to_ui(&win, &snap);
                        }
                        Err(err) => set_banner(&win, "danger", &err.to_string()),
                    }
                }
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_batch_options_changed(move || {
            if let Some(win) = weak.upgrade() {
                let mut s = st.borrow_mut();
                s.config.batch.dry_run = win.get_batch_dry_run();
                s.config.batch.include_subfolders = win.get_batch_include_subfolders();
                let _ = s.config.save_to_path(&s.config_path);
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_request_start_batch(move || {
            if let Some(win) = weak.upgrade() {
                let mut s = st.borrow_mut();
                pull_ai_config_from_ui(&win, &mut s);
                s.config.batch.dry_run = win.get_batch_dry_run();
                s.config.batch.include_subfolders = win.get_batch_include_subfolders();

                let Some(folder) = s.config.batch.folder_path.clone() else {
                    set_banner(
                        &win,
                        "warning",
                        "Select a dataset folder before starting filtering.",
                    );
                    return;
                };
                if s.config.ai.model_path.is_none() {
                    set_banner(
                        &win,
                        "warning",
                        "Select an ONNX model first to automatically read its classes and filter images.",
                    );
                    return;
                }

                if s.config.batch.dry_run {
                    start_batch_now(&win, &mut s);
                } else {
                    let scan_count = s
                        .batch_runner
                        .scan_only(&folder, s.config.batch.include_subfolders)
                        .map(|(c, _)| c)
                        .unwrap_or(0);
                    let classes_str = format_selected_classes_summary(
                        &s.loaded_labels,
                        &s.config.ai.allowed_classes,
                    );
                    let summary = format!(
                        "Folder: {}\nPNG Files: {}\nInclude Subfolders: {}\nModel: {}\nRules: Conf >= {:.2}, IoU <= {:.2}, Min Objects >= {}\n{}",
                        folder.display(),
                        scan_count,
                        if s.config.batch.include_subfolders {
                            "Yes"
                        } else {
                            "No"
                        },
                        s.config
                            .ai
                            .model_path
                            .as_ref()
                            .and_then(|p| p.file_name())
                            .and_then(|n| n.to_str())
                            .unwrap_or("Unknown"),
                        s.config.ai.confidence_threshold,
                        s.config.ai.iou_threshold,
                        s.config.ai.min_object_count,
                        classes_str
                    );
                    win.set_delete_confirm_summary(SharedString::from(summary));
                    win.set_show_delete_confirm(true);
                }
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_confirm_permanent_delete(move || {
            if let Some(win) = weak.upgrade() {
                win.set_show_delete_confirm(false);
                start_batch_now(&win, &mut st.borrow_mut());
            }
        });
    }

    {
        let weak = window.as_weak();
        window.on_cancel_delete_confirm(move || {
            if let Some(win) = weak.upgrade() {
                win.set_show_delete_confirm(false);
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_toggle_pause_batch(move || {
            if let Some(win) = weak.upgrade() {
                let s = st.borrow();
                let snap = s.batch_runner.snapshot();
                if snap.state == BatchRunState::Paused {
                    s.batch_runner.resume();
                } else if snap.state == BatchRunState::Running {
                    s.batch_runner.pause();
                }
                sync_batch_to_ui(&win, &s.batch_runner.snapshot());
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_cancel_batch(move || {
            if let Some(win) = weak.upgrade() {
                let mut s = st.borrow_mut();
                s.batch_runner.cancel();
                sync_batch_to_ui(&win, &s.batch_runner.snapshot());
            }
        });
    }

    // Settings callbacks
    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_apply_hotkey(move |spec| {
            if let Some(win) = weak.upgrade() {
                st.borrow_mut().config.global_hotkey = spec.trim().to_string();
                bind_global_hotkeys(&win, &st);
                let s = st.borrow();
                let _ = s.config.save_to_path(&s.config_path);
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_browse_ort_dll(move || {
            if let Some(win) = weak.upgrade() {
                let picked = pick_file(
                    "Select onnxruntime.dll",
                    "ONNX Runtime Library (*.dll)",
                    "*.dll",
                );
                if let Some(path) = picked {
                    let mut s = st.borrow_mut();
                    s.config.ai.onnxruntime_dll_path = Some(path.clone());
                    win.set_ort_dll_path(SharedString::from(path.display().to_string()));
                    refresh_hardware_probe(&win, &s);
                    let _ = s.config.save_to_path(&s.config_path);
                }
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_save_settings(move || {
            if let Some(win) = weak.upgrade() {
                let mut s = st.borrow_mut();
                pull_settings_from_ui(&win, &mut s);
                match s.config.save_to_path(&s.config_path) {
                    Ok(()) => set_banner(
                        &win,
                        "success",
                        &format!("Settings saved to {}", s.config_path.display()),
                    ),
                    Err(err) => set_banner(&win, "danger", &err.to_string()),
                }
            }
        });
    }

    {
        let weak = window.as_weak();
        let st = Rc::clone(state);
        window.on_reset_settings(move || {
            if let Some(win) = weak.upgrade() {
                let mut s = st.borrow_mut();
                s.config = AppConfig::default();
                s.config.batch.folder_path = Some(s.config.capture.output_dir.clone());
                s.loaded_labels.clear();
                let _ = s.config.save_to_path(&s.config_path);
                sync_state_to_ui(&win, &s);
                restart_idle_preview(&mut s);
                drop(s);
                bind_global_hotkeys(&win, &st);
                set_banner(&win, "info", "All settings have been reset to defaults.");
            }
        });
    }
}

fn trigger_model_inspect(window: &MainWindow, state: &Rc<RefCell<AppState>>) {
    let ai_cfg = {
        let mut s = state.borrow_mut();
        pull_ai_config_from_ui(window, &mut s);
        s.config.ai.clone()
    };

    window.set_model_inspecting(true);
    window.set_model_status_text(SharedString::from(
        "Loading ONNX model, reading embedded classes, and running GPU warm-up...",
    ));
    window.set_model_status_tone(SharedString::from("info"));

    let weak_cb = window.as_weak();
    let metrics = Arc::clone(&state.borrow().metrics);
    let state_weak = Rc::downgrade(state);

    // Inspect on a worker thread, then hop back to the UI thread via invoke_from_event_loop.
    // `Rc<RefCell<AppState>>` is !Send, so we pass a lightweight channel that tick_ui_updates drains OR
    // update UI directly and pass labels back through a shared Mutex.
    let _ = state_weak;
    let pending_labels = Arc::new(Mutex::new(None::<(Vec<String>, u32, u32)>));
    let worker_labels = Arc::clone(&pending_labels);

    std::thread::Builder::new()
        .name("autocrop-model-inspect".to_string())
        .spawn(move || {
            let res = InferenceEngine::load(&ai_cfg).map(|e| e.info().clone());
            if let Ok(ref info) = res {
                *worker_labels.lock() =
                    Some((info.labels.clone(), info.input_width, info.input_height));
            }
            let _ = slint::invoke_from_event_loop(move || {
                if let Some(w) = weak_cb.upgrade() {
                    w.set_model_inspecting(false);
                    match res {
                        Ok(info) => {
                            metrics.set_active_ep(info.active_provider.clone());
                            w.set_stat_active_ep(SharedString::from(info.active_provider.clone()));
                            w.set_model_input_w_text(SharedString::from(
                                info.input_width.to_string(),
                            ));
                            w.set_model_input_h_text(SharedString::from(
                                info.input_height.to_string(),
                            ));
                            w.set_model_status_text(SharedString::from(format!(
                                "Model Ready: {}",
                                info.summary_line()
                            )));
                            w.set_model_status_tone(SharedString::from("success"));
                            let chips: Vec<ClassChipItem> = info
                                .labels
                                .iter()
                                .enumerate()
                                .map(|(id, name)| ClassChipItem {
                                    id: id as i32,
                                    name: SharedString::from(name.as_str()),
                                    selected: ai_cfg.allowed_classes.contains(&id),
                                })
                                .collect();
                            w.set_model_classes(ModelRc::new(VecModel::from(chips)));
                            w.set_selected_classes_summary(SharedString::from(
                                format_selected_classes_summary(
                                    &info.labels,
                                    &ai_cfg.allowed_classes,
                                ),
                            ));
                        }
                        Err(err) => {
                            w.set_model_status_text(SharedString::from(format!(
                                "Model Inspection Failed: {err}"
                            )));
                            w.set_model_status_tone(SharedString::from("danger"));
                        }
                    }
                }
            });
        })
        .ok();

    // Sync loaded labels into AppState on next UI tick once worker completes.
    let st_sync = Rc::clone(state);
    let weak_sync = window.as_weak();
    let timer = Timer::default();
    let timer_rc = Rc::new(RefCell::new(Some(timer)));
    let timer_handle = Rc::clone(&timer_rc);
    if let Some(t) = timer_rc.borrow().as_ref() {
        t.start(TimerMode::Repeated, Duration::from_millis(80), move || {
            if let Some((labels, w_px, h_px)) = pending_labels.lock().take() {
                let mut s = st_sync.borrow_mut();
                s.loaded_labels = labels;
                s.config.ai.input_width = w_px;
                s.config.ai.input_height = h_px;
                // Prune any saved class IDs that exceed this model's class range.
                let max_len = s.loaded_labels.len();
                s.config.ai.allowed_classes.retain(|&id| id < max_len);
                if let Some(win) = weak_sync.upgrade() {
                    sync_class_chips_to_ui(&win, &s);
                }
                let _ = s.config.save_to_path(&s.config_path);
                if let Some(t_inner) = timer_handle.borrow_mut().take() {
                    t_inner.stop();
                }
            } else if let Some(win) = weak_sync.upgrade()
                && !win.get_model_inspecting()
                && let Some(t_inner) = timer_handle.borrow_mut().take()
            {
                t_inner.stop();
            }
        });
    }
}

fn restart_idle_preview(state: &mut AppState) {
    if let Some(mut old) = state.idle_preview.take() {
        old.stop();
    }
    if state.pipeline.is_some() {
        return;
    }
    if let Ok(mon) = select_monitor(&state.monitors, state.config.capture.monitor_id.as_deref())
        && CenterCropRect::compute(
            mon.physical_width,
            mon.physical_height,
            state.config.capture.crop_size,
        )
        .is_ok()
        && let Ok(stream) = LivePreviewStream::start(&state.config, mon, Arc::clone(&state.preview))
    {
        state.idle_preview = Some(stream);
    }
}

fn toggle_capture_action(window: &MainWindow, state: &mut AppState) {
    if state.pipeline.is_some() {
        let policy = state.config.capture.stop_flush_policy;
        if let Some(mut pipe) = state.pipeline.take() {
            pipe.stop(policy);
        }
        window.set_capture_running(false);
        update_crop_validation_and_overlay(window, state);
        restart_idle_preview(state);
        set_banner(window, "info", "Capture stopped safely.");
        return;
    }

    // Stop idle preview before starting dedicated capture pipeline so only one WGC session runs.
    if let Some(mut idle) = state.idle_preview.take() {
        idle.stop();
    }

    pull_settings_from_ui(window, state);
    pull_ai_config_from_ui(window, state);

    let monitor = match select_monitor(&state.monitors, state.config.capture.monitor_id.as_deref())
    {
        Ok(m) => m,
        Err(err) => {
            restart_idle_preview(state);
            set_banner(window, "danger", &err.to_string());
            return;
        }
    };

    if let Err(err) = CenterCropRect::compute(
        monitor.physical_width,
        monitor.physical_height,
        state.config.capture.crop_size,
    ) {
        window.set_crop_validation_error(SharedString::from(err.to_string()));
        restart_idle_preview(state);
        set_banner(window, "danger", &err.to_string());
        return;
    }

    let mut run_config = state.config.clone();
    if state.mode == AppMode::CaptureOnly {
        run_config.ai.enabled = false;
        run_config.ai.realtime_enabled = false;
    }

    match CapturePipeline::start(
        &run_config,
        monitor,
        Arc::clone(&state.metrics),
        Arc::clone(&state.preview),
    ) {
        Ok(pipe) => {
            state.pipeline = Some(pipe);
            window.set_capture_running(true);
            update_crop_validation_and_overlay(window, state);
            set_banner(
                window,
                "success",
                &format!(
                    "Capture started: {}x{} lossless PNG -> {}",
                    state.config.capture.crop_size,
                    state.config.capture.crop_size,
                    state.config.capture.output_dir.display()
                ),
            );
        }
        Err(err) => {
            window.set_capture_running(false);
            update_crop_validation_and_overlay(window, state);
            restart_idle_preview(state);
            set_banner(window, "danger", &format!("Failed to start capture: {err}"));
        }
    }
}

fn start_batch_now(window: &MainWindow, state: &mut AppState) {
    let Some(folder) = state.config.batch.folder_path.clone() else {
        set_banner(window, "warning", "Select a dataset folder first.");
        return;
    };

    let log_dir = state
        .config_path
        .parent()
        .map(|p| p.join("logs"))
        .unwrap_or_else(|| PathBuf::from("logs"));

    let request = BatchFilterRequest {
        folder,
        include_subfolders: state.config.batch.include_subfolders,
        dry_run: state.config.batch.dry_run,
        decode_workers: state.config.batch.decode_workers,
        ai_config: state.config.ai.clone(),
        log_dir,
    };

    match state.batch_runner.start(request) {
        Ok(()) => {
            sync_batch_to_ui(window, &state.batch_runner.snapshot());
            set_banner(
                window,
                if state.config.batch.dry_run {
                    "info"
                } else {
                    "warning"
                },
                if state.config.batch.dry_run {
                    "Batch Dry Run started. No files will be modified."
                } else {
                    "Batch Permanent Delete filtering started."
                },
            );
        }
        Err(err) => set_banner(window, "danger", &err.to_string()),
    }
}

fn tick_ui_updates(window: &MainWindow, state: &mut AppState) {
    expire_banner_if_due(window);

    let mut should_stop_pipe = false;
    if let Some(pipe) = state.pipeline.as_ref() {
        for notice in pipe.poll_notices() {
            match notice {
                PipelineNotice::Info(m) => set_banner(window, "info", &m),
                PipelineNotice::Warning(m) => set_banner(window, "warning", &m),
                PipelineNotice::Error(m) => set_banner(window, "danger", &m),
                PipelineNotice::AutoStopped(m) => {
                    set_banner(window, "warning", &m);
                    should_stop_pipe = true;
                }
            }
        }
        if !pipe.is_running() {
            should_stop_pipe = true;
        }
    }
    if should_stop_pipe {
        let policy = state.config.capture.stop_flush_policy;
        if let Some(mut pipe) = state.pipeline.take() {
            pipe.stop(policy);
        }
        window.set_capture_running(false);
        update_crop_validation_and_overlay(window, state);
        restart_idle_preview(state);
    }

    if let Some(snap) = state.preview.lock().clone()
        && snap.frame_seq != state.last_preview_seq
    {
        state.last_preview_seq = snap.frame_seq;
        let img = build_preview_image(&snap.rgb24, snap.width, snap.height, &snap.detections);
        window.set_preview_image(img);
        window.set_has_preview(true);
    }

    let tel = state.metrics.snapshot(
        state.config.capture.target_fps,
        &mut state.system_telemetry,
        &state.config.capture.output_dir,
    );

    window.set_stat_fps(SharedString::from(format!(
        "{:.1} / {:.1}",
        tel.current_fps, tel.target_fps
    )));
    window.set_stat_saved(SharedString::from(tel.saved_images.to_string()));
    window.set_stat_filtered_out(SharedString::from(tel.filtered_out_images.to_string()));
    window.set_stat_dropped(SharedString::from(tel.dropped_frames.to_string()));
    window.set_stat_duplicates(SharedString::from(tel.duplicate_frames.to_string()));
    window.set_stat_queue(SharedString::from(format!(
        "{} / {}",
        tel.queue_size, tel.queue_capacity
    )));
    window.set_stat_capture_ms(SharedString::from(format!(
        "{:.2} ms",
        tel.capture_latency.avg_ms
    )));
    window.set_stat_crop_ms(SharedString::from(format!(
        "{:.2} ms",
        tel.crop_latency.avg_ms
    )));
    window.set_stat_ai_ms(SharedString::from(if tel.inference_latency.count > 0 {
        format!("{:.1} ms", tel.inference_latency.avg_ms)
    } else {
        "N/A".to_string()
    }));
    window.set_stat_png_ms(SharedString::from(format!(
        "{:.2} ms",
        tel.png_encode_latency.avg_ms
    )));
    window.set_stat_disk_mb_s(SharedString::from(format!(
        "{:.2} MB/s",
        tel.disk_throughput_mb_s
    )));
    window.set_stat_cpu(SharedString::from(
        tel.cpu_usage_pct
            .map(|v| format!("{v:.1}%"))
            .unwrap_or_else(|| "N/A".to_string()),
    ));
    window.set_stat_gpu(SharedString::from(
        tel.gpu_usage_pct
            .map(|v| format!("{v:.1}%"))
            .unwrap_or_else(|| "N/A".to_string()),
    ));
    window.set_stat_ram(SharedString::from(format!("{:.0} MB", tel.process_ram_mb)));
    window.set_stat_vram(SharedString::from(
        match (tel.vram_used_mb, tel.vram_budget_mb) {
            (Some(used), Some(budget)) => format!("{used:.0} / {budget:.0} MB"),
            _ => "N/A".to_string(),
        },
    ));
    window.set_stat_disk_free(SharedString::from(
        tel.available_disk_mb
            .map(|mb| format!("{:.1} GB", mb as f64 / 1024.0))
            .unwrap_or_else(|| "N/A".to_string()),
    ));
    window.set_stat_active_ep(SharedString::from(tel.active_execution_provider));
    window.set_stat_active_backend(SharedString::from(tel.active_capture_backend));

    let batch_snap = state.batch_runner.snapshot();
    sync_batch_to_ui(window, &batch_snap);
}

fn bind_global_hotkeys(window: &MainWindow, state: &Rc<RefCell<AppState>>) {
    let cap_spec = {
        let mut s = state.borrow_mut();
        s.hotkey_listener = None;
        s.config.global_hotkey.clone()
    };

    let weak = window.as_weak();
    match GlobalHotkeyListener::start(&cap_spec, move || {
        let weak_cb = weak.clone();
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(w) = weak_cb.upgrade() {
                w.invoke_toggle_capture();
            }
        });
    }) {
        Ok((listener, report)) => {
            state.borrow_mut().hotkey_listener = listener;
            window.set_hotkey_status(SharedString::from(report.status));
        }
        Err(err) => {
            window.set_hotkey_status(SharedString::from(format!("Error: {err}")));
        }
    }
}

fn update_crop_validation_and_overlay(window: &MainWindow, state: &AppState) {
    if let Ok(mon) = select_monitor(&state.monitors, state.config.capture.monitor_id.as_deref()) {
        window.set_monitor_summary(SharedString::from(format!(
            "{} ({}x{} @ {:.0}%)",
            mon.display_name,
            mon.physical_width,
            mon.physical_height,
            mon.dpi_scale * 100.0
        )));
        match CenterCropRect::compute(
            mon.physical_width,
            mon.physical_height,
            state.config.capture.crop_size,
        ) {
            Ok(rect) => {
                window.set_crop_validation_error(SharedString::from(""));
                window.set_crop_rect_summary(SharedString::from(format!(
                    "{}x{} px | L:{} T:{} R:{} B:{}",
                    rect.crop_size, rect.crop_size, rect.left, rect.top, rect.right, rect.bottom
                )));
            }
            Err(err) => {
                window.set_crop_validation_error(SharedString::from(err.to_string()));
                window.set_crop_rect_summary(SharedString::from("Invalid crop size"));
            }
        }
    }
}

fn sync_class_chips_to_ui(window: &MainWindow, state: &AppState) {
    let chips: Vec<ClassChipItem> = state
        .loaded_labels
        .iter()
        .enumerate()
        .map(|(id, name)| ClassChipItem {
            id: id as i32,
            name: SharedString::from(name.as_str()),
            selected: state.config.ai.allowed_classes.contains(&id),
        })
        .collect();
    window.set_model_classes(ModelRc::new(VecModel::from(chips)));
    window.set_selected_classes_summary(SharedString::from(format_selected_classes_summary(
        &state.loaded_labels,
        &state.config.ai.allowed_classes,
    )));
}

fn format_selected_classes_summary(labels: &[String], allowed: &[usize]) -> String {
    if labels.is_empty() {
        return "Load an .onnx model to automatically read its classes.".to_string();
    }
    if allowed.is_empty() {
        return format!(
            "Active Filter: Any of {} model classes (click chips to restrict)",
            labels.len()
        );
    }
    let names: Vec<String> = allowed
        .iter()
        .map(|&id| {
            labels
                .get(id)
                .map(|n| format!("{id}:{n}"))
                .unwrap_or_else(|| format!("{id}:class_{id}"))
        })
        .collect();
    format!(
        "Active Filter ({}/{}): {}",
        allowed.len(),
        labels.len(),
        names.join(", ")
    )
}

fn sync_state_to_ui(window: &MainWindow, state: &AppState) {
    let dark = state.config.theme == ThemeMode::Dark;
    window.set_dark_mode(dark);
    window.global::<Theme>().set_dark(dark);

    sync_monitors_to_ui(window, state);
    sync_gpus_to_ui(window, state);
    sync_rate_to_ui(window, state);

    window.set_crop_size(state.config.capture.crop_size as i32);
    window.set_custom_crop_text(SharedString::from(
        state.config.capture.crop_size.to_string(),
    ));
    update_crop_validation_and_overlay(window, state);

    window.set_output_dir(SharedString::from(
        state.config.capture.output_dir.display().to_string(),
    ));
    window.set_include_cursor(state.config.capture.include_cursor);
    window.set_skip_duplicates(state.config.capture.skip_duplicate_frames);
    window.set_max_saved_text(SharedString::from(
        state.config.capture.max_saved_images.to_string(),
    ));
    window.set_stop_flush_idx(match state.config.capture.stop_flush_policy {
        StopFlushPolicy::DrainQueued => 0,
        StopFlushPolicy::DiscardQueued => 1,
    });

    // AI config
    window.set_ai_enabled(state.config.ai.enabled);
    window.set_ai_realtime_enabled(state.config.ai.realtime_enabled);
    window.set_model_path(SharedString::from(
        state
            .config
            .ai
            .model_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
    ));
    window.set_labels_path(SharedString::from(
        state
            .config
            .ai
            .labels_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
    ));
    window.set_model_arch_idx(arch_to_idx(state.config.ai.architecture));
    window.set_model_input_w_text(SharedString::from(state.config.ai.input_width.to_string()));
    window.set_model_input_h_text(SharedString::from(state.config.ai.input_height.to_string()));
    window.set_color_order_idx(match state.config.ai.color_order {
        ColorChannelOrder::Rgb => 0,
        ColorChannelOrder::Bgr => 1,
    });
    window.set_conf_threshold_text(SharedString::from(format!(
        "{:.2}",
        state.config.ai.confidence_threshold
    )));
    window.set_iou_threshold_text(SharedString::from(format!(
        "{:.2}",
        state.config.ai.iou_threshold
    )));
    window.set_min_objects_text(SharedString::from(
        state.config.ai.min_object_count.to_string(),
    ));
    sync_class_chips_to_ui(window, state);
    window.set_provider_idx(provider_to_idx(state.config.ai.provider));
    window.set_batch_size_text(SharedString::from(state.config.ai.batch_size.to_string()));

    // Batch config
    window.set_batch_folder(SharedString::from(
        state
            .config
            .batch
            .folder_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
    ));
    window.set_batch_include_subfolders(state.config.batch.include_subfolders);
    window.set_batch_dry_run(state.config.batch.dry_run);

    // Settings
    window.set_hotkey_text(SharedString::from(state.config.global_hotkey.clone()));
    window.set_png_encoder_idx(match state.config.capture.png_encoder_backend {
        PngEncoderBackend::NativePng => 0,
        PngEncoderBackend::WindowsImagingComponent => 1,
    });
    window.set_png_compression_idx(match state.config.capture.png_compression {
        PngCompressionLevel::Uncompressed => 0,
        PngCompressionLevel::UltraFast => 1,
        PngCompressionLevel::Fast => 2,
        PngCompressionLevel::Balanced => 3,
        PngCompressionLevel::High => 4,
    });
    window.set_queue_size_text(SharedString::from(
        state.config.performance.frame_queue_size.to_string(),
    ));
    window.set_encoder_workers_text(SharedString::from(
        state.config.performance.encoder_workers.to_string(),
    ));
    window.set_preview_fps_text(SharedString::from(
        state.config.capture.preview_max_fps.to_string(),
    ));
    window.set_min_disk_mb_text(SharedString::from(
        state.config.capture.min_free_disk_mb.to_string(),
    ));
    window.set_ort_dll_path(SharedString::from(
        state
            .config
            .ai
            .onnxruntime_dll_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
    ));
}

fn sync_monitors_to_ui(window: &MainWindow, state: &AppState) {
    let labels: Vec<SharedString> = if state.monitors.is_empty() {
        vec![SharedString::from("No Display Monitor Detected")]
    } else {
        state
            .monitors
            .iter()
            .map(|m| SharedString::from(m.label()))
            .collect()
    };
    window.set_monitor_list(ModelRc::new(VecModel::from(labels)));

    let selected_idx = state
        .config
        .capture
        .monitor_id
        .as_deref()
        .and_then(|id| state.monitors.iter().position(|m| m.id == id))
        .unwrap_or(0);
    window.set_selected_monitor_idx(selected_idx as i32);
}

fn sync_gpus_to_ui(window: &MainWindow, state: &AppState) {
    let labels: Vec<SharedString> = if state.gpus.is_empty() {
        vec![SharedString::from("Default GPU")]
    } else {
        state
            .gpus
            .iter()
            .map(|g| {
                SharedString::from(format!(
                    "GPU {}: {} [{} | {} MB VRAM]",
                    g.index,
                    g.name,
                    g.vendor_name(),
                    g.dedicated_vram_mb
                ))
            })
            .collect()
    };
    window.set_gpu_list(ModelRc::new(VecModel::from(labels)));
    let idx = state
        .config
        .performance
        .preferred_gpu_index
        .min(state.gpus.len().saturating_sub(1));
    window.set_selected_gpu_idx(idx as i32);
}

fn sync_rate_to_ui(window: &MainWindow, state: &AppState) {
    window.set_fps_text(SharedString::from(format_compact_num(
        state.config.capture.target_fps,
    )));
    window.set_interval_ms_text(SharedString::from(format_compact_num(
        state.config.capture.capture_interval_ms,
    )));
    window.set_active_fps_preset(match_fps_preset(state.config.capture.target_fps));
}

fn refresh_hardware_probe(window: &MainWindow, state: &AppState) {
    let probe = probe_hardware_providers(state.config.ai.onnxruntime_dll_path.as_deref());
    let summary = if probe.runtime_loaded {
        let mut eps = Vec::new();
        if probe.tensorrt {
            eps.push("TensorRT");
        }
        if probe.cuda {
            eps.push("CUDA");
        }
        if probe.directml {
            eps.push("DirectML");
        }
        if probe.openvino {
            eps.push("OpenVINO");
        }
        eps.push("CPU");
        format!("ORT Loaded | Available EPs: {}", eps.join(", "))
    } else {
        format!(
            "ORT Unavailable: {}",
            probe
                .runtime_error
                .unwrap_or_else(|| "onnxruntime.dll missing".to_string())
        )
    };
    window.set_hardware_probe_summary(SharedString::from(summary));
}

fn sync_batch_to_ui(window: &MainWindow, snap: &crate::filtering::batch::BatchProgressSnapshot) {
    let is_running = matches!(snap.state, BatchRunState::Running | BatchRunState::Paused);
    window.set_batch_running(is_running);
    window.set_batch_paused(snap.state == BatchRunState::Paused);
    let pct = if snap.total_images > 0 {
        (snap.processed_images as f32 / snap.total_images as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    window.set_batch_progress(pct);
    window.set_batch_total(SharedString::from(snap.total_images.to_string()));
    window.set_batch_processed(SharedString::from(snap.processed_images.to_string()));
    window.set_batch_valid(SharedString::from(snap.valid_images.to_string()));
    window.set_batch_invalid(SharedString::from(snap.invalid_images.to_string()));
    window.set_batch_deleted(SharedString::from(snap.deleted_images.to_string()));
    window.set_batch_errors(SharedString::from(snap.processing_errors.to_string()));
    window.set_batch_speed(SharedString::from(format!(
        "{:.1} img/s",
        snap.speed_imgs_per_sec
    )));
    window.set_batch_eta(SharedString::from(match snap.eta_seconds {
        Some(sec) if sec <= 0.5 && snap.state == BatchRunState::Completed => "Done".to_string(),
        Some(sec) => format_eta(sec),
        None => "N/A".to_string(),
    }));
    window.set_batch_status_text(SharedString::from(snap.last_message.clone()));
    window.set_batch_audit_log(SharedString::from(
        snap.audit_log_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "None".to_string()),
    ));
}

fn pull_ai_config_from_ui(window: &MainWindow, state: &mut AppState) {
    state.config.ai.enabled = window.get_ai_enabled();
    state.config.ai.realtime_enabled = window.get_ai_realtime_enabled();
    state.config.ai.architecture = idx_to_arch(window.get_model_arch_idx());
    state.config.ai.provider = idx_to_provider(window.get_provider_idx());
    state.config.ai.color_order = if window.get_color_order_idx() == 1 {
        ColorChannelOrder::Bgr
    } else {
        ColorChannelOrder::Rgb
    };
    if let Ok(w) = window.get_model_input_w_text().trim().parse::<u32>() {
        state.config.ai.input_width = w.clamp(32, 4096);
    }
    if let Ok(h) = window.get_model_input_h_text().trim().parse::<u32>() {
        state.config.ai.input_height = h.clamp(32, 4096);
    }
    if let Ok(c) = window.get_conf_threshold_text().trim().parse::<f32>() {
        state.config.ai.confidence_threshold = c.clamp(0.01, 0.99);
    }
    if let Ok(i) = window.get_iou_threshold_text().trim().parse::<f32>() {
        state.config.ai.iou_threshold = i.clamp(0.01, 0.99);
    }
    if let Ok(m) = window.get_min_objects_text().trim().parse::<usize>() {
        state.config.ai.min_object_count = m.max(1);
    }
    if let Ok(b) = window.get_batch_size_text().trim().parse::<usize>() {
        state.config.ai.batch_size = b.clamp(1, 64);
    }
}

fn pull_settings_from_ui(window: &MainWindow, state: &mut AppState) {
    state.config.capture.png_encoder_backend = match window.get_png_encoder_idx() {
        1 => PngEncoderBackend::WindowsImagingComponent,
        _ => PngEncoderBackend::NativePng,
    };
    state.config.capture.png_compression = match window.get_png_compression_idx() {
        0 => PngCompressionLevel::Uncompressed,
        1 => PngCompressionLevel::UltraFast,
        2 => PngCompressionLevel::Fast,
        3 => PngCompressionLevel::Balanced,
        _ => PngCompressionLevel::High,
    };
    if let Ok(q) = window.get_queue_size_text().trim().parse::<usize>() {
        state.config.performance.frame_queue_size = q.clamp(2, 128);
    }
    if let Ok(w) = window.get_encoder_workers_text().trim().parse::<usize>() {
        state.config.performance.encoder_workers = w.min(32);
    }
    if let Ok(p) = window.get_preview_fps_text().trim().parse::<u32>() {
        state.config.capture.preview_max_fps = p.clamp(1, 30);
    }
    if let Ok(d) = window.get_min_disk_mb_text().trim().parse::<u64>() {
        state.config.capture.min_free_disk_mb = d;
    }
    let gpu_idx = window.get_selected_gpu_idx().max(0) as usize;
    state.config.performance.preferred_gpu_index = gpu_idx;
    state.config.ai.gpu_device_id = gpu_idx as i32;
    state.system_telemetry.set_gpu_index(gpu_idx as u32);
}

static BANNER_EXPIRES_AT: Mutex<Option<Instant>> = Mutex::new(None);

fn set_banner(window: &MainWindow, tone: &str, message: &str) {
    window.set_banner_tone(SharedString::from(tone));
    window.set_banner_message(SharedString::from(message));
    let mut deadline = BANNER_EXPIRES_AT.lock();
    if message.is_empty() {
        *deadline = None;
    } else {
        let ttl = match tone {
            "danger" | "warning" => Duration::from_secs(7),
            _ => Duration::from_secs(4),
        };
        *deadline = Some(Instant::now() + ttl);
    }
}

fn expire_banner_if_due(window: &MainWindow) {
    let mut deadline = BANNER_EXPIRES_AT.lock();
    let Some(exp) = *deadline else {
        return;
    };
    if window.get_banner_message().is_empty() {
        *deadline = None;
        return;
    }
    if Instant::now() >= exp {
        *deadline = None;
        window.set_banner_message(SharedString::new());
    }
}

fn format_compact_num(v: f64) -> String {
    if (v - v.round()).abs() < 0.01 {
        format!("{}", v.round() as i64)
    } else {
        format!("{v:.2}")
    }
}

fn match_fps_preset(fps: f64) -> i32 {
    for p in [1, 5, 10, 15, 30, 60] {
        if (fps - p as f64).abs() < 0.05 {
            return p;
        }
    }
    -1
}

fn format_eta(seconds: f64) -> String {
    let total = seconds.round().max(0.0) as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h}h {m:02}m {s:02}s")
    } else if m > 0 {
        format!("{m}m {s:02}s")
    } else {
        format!("{s}s")
    }
}

fn arch_to_idx(a: ModelArchitecture) -> i32 {
    match a {
        ModelArchitecture::Auto => 0,
        ModelArchitecture::YoloV8 => 1,
        ModelArchitecture::YoloV5 => 2,
        ModelArchitecture::YoloV10 => 3,
        ModelArchitecture::Yolo11 => 4,
        ModelArchitecture::GenericPostNms => 5,
    }
}

fn idx_to_arch(idx: i32) -> ModelArchitecture {
    match idx {
        1 => ModelArchitecture::YoloV8,
        2 => ModelArchitecture::YoloV5,
        3 => ModelArchitecture::YoloV10,
        4 => ModelArchitecture::Yolo11,
        5 => ModelArchitecture::GenericPostNms,
        _ => ModelArchitecture::Auto,
    }
}

fn provider_to_idx(p: ExecutionProviderChoice) -> i32 {
    match p {
        ExecutionProviderChoice::Auto => 0,
        ExecutionProviderChoice::DirectMl => 1,
        ExecutionProviderChoice::Cuda => 2,
        ExecutionProviderChoice::TensorRt => 3,
        ExecutionProviderChoice::OpenVino => 4,
        ExecutionProviderChoice::Cpu => 5,
    }
}

fn idx_to_provider(idx: i32) -> ExecutionProviderChoice {
    match idx {
        1 => ExecutionProviderChoice::DirectMl,
        2 => ExecutionProviderChoice::Cuda,
        3 => ExecutionProviderChoice::TensorRt,
        4 => ExecutionProviderChoice::OpenVino,
        5 => ExecutionProviderChoice::Cpu,
        _ => ExecutionProviderChoice::Auto,
    }
}

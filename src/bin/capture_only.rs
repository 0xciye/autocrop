#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use tracing_subscriber::EnvFilter;

fn main() {
    autocrop::capture::monitor::enable_per_monitor_dpi_awareness();

    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();

    if let Err(err) = autocrop::app::run_desktop_app(autocrop::app::AppMode::CaptureOnly) {
        tracing::error!(error = %err, "Application terminated with error");
        eprintln!("AutoCrop Capture failed to start: {err}");
        std::process::exit(1);
    }
}

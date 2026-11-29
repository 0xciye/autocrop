pub mod app;
pub mod capture;
pub mod config;
pub mod error;
pub mod filtering;
pub mod graphics;
pub mod inference;
pub mod pipeline;
pub mod storage;
pub mod telemetry;
pub mod ui;

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use sysinfo::{Pid, ProcessesToUpdate, System};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
    IDXGIAdapter3, IDXGIFactory1,
};
use windows::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
use windows::Win32::System::Performance::{
    PDH_FMT_COUNTERVALUE, PDH_FMT_DOUBLE, PdhAddEnglishCounterW, PdhCloseQuery,
    PdhCollectQueryData, PdhGetFormattedCounterValue, PdhOpenQueryW,
};
use windows::core::{HSTRING, Interface};

#[derive(Debug, Clone, Default)]
pub struct LatencySummary {
    pub avg_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub count: usize,
}

#[derive(Debug)]
pub struct LatencyWindow {
    samples_us: VecDeque<u64>,
    capacity: usize,
}

impl LatencyWindow {
    pub fn new(capacity: usize) -> Self {
        Self {
            samples_us: VecDeque::with_capacity(capacity),
            capacity: capacity.max(1),
        }
    }

    pub fn push(&mut self, duration: Duration) {
        if self.samples_us.len() == self.capacity {
            self.samples_us.pop_front();
        }
        self.samples_us.push_back(duration.as_micros() as u64);
    }

    pub fn clear(&mut self) {
        self.samples_us.clear();
    }

    pub fn summary(&self) -> LatencySummary {
        if self.samples_us.is_empty() {
            return LatencySummary::default();
        }
        let mut sorted: Vec<u64> = self.samples_us.iter().copied().collect();
        sorted.sort_unstable();
        let len = sorted.len();
        let sum: u128 = sorted.iter().map(|&v| v as u128).sum();
        let avg_ms = (sum as f64 / len as f64) / 1000.0;
        let pct = |p: f64| -> f64 {
            let idx = (((len - 1) as f64) * p).round() as usize;
            sorted[idx.min(len - 1)] as f64 / 1000.0
        };
        LatencySummary {
            avg_ms,
            p50_ms: pct(0.50),
            p95_ms: pct(0.95),
            p99_ms: pct(0.99),
            count: len,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TelemetrySnapshot {
    pub current_fps: f64,
    pub target_fps: f64,
    pub captured_frames: u64,
    pub saved_images: u64,
    pub filtered_out_images: u64,
    pub dropped_frames: u64,
    pub duplicate_frames: u64,
    pub processing_errors: u64,
    pub queue_size: usize,
    pub queue_capacity: usize,
    pub capture_latency: LatencySummary,
    pub crop_latency: LatencySummary,
    pub inference_latency: LatencySummary,
    pub png_encode_latency: LatencySummary,
    pub disk_throughput_mb_s: f64,
    pub cpu_usage_pct: Option<f32>,
    pub gpu_usage_pct: Option<f64>,
    pub ram_used_mb: f64,
    pub ram_total_mb: f64,
    pub process_ram_mb: f64,
    pub vram_used_mb: Option<f64>,
    pub vram_budget_mb: Option<f64>,
    pub available_disk_mb: Option<u64>,
    pub active_execution_provider: String,
    pub active_capture_backend: String,
}

impl Default for TelemetrySnapshot {
    fn default() -> Self {
        Self {
            current_fps: 0.0,
            target_fps: 0.0,
            captured_frames: 0,
            saved_images: 0,
            filtered_out_images: 0,
            dropped_frames: 0,
            duplicate_frames: 0,
            processing_errors: 0,
            queue_size: 0,
            queue_capacity: 0,
            capture_latency: LatencySummary::default(),
            crop_latency: LatencySummary::default(),
            inference_latency: LatencySummary::default(),
            png_encode_latency: LatencySummary::default(),
            disk_throughput_mb_s: 0.0,
            cpu_usage_pct: None,
            gpu_usage_pct: None,
            ram_used_mb: 0.0,
            ram_total_mb: 0.0,
            process_ram_mb: 0.0,
            vram_used_mb: None,
            vram_budget_mb: None,
            available_disk_mb: None,
            active_execution_provider: "Not Loaded".to_string(),
            active_capture_backend: "Idle".to_string(),
        }
    }
}

pub struct PipelineMetrics {
    pub captured_frames: AtomicU64,
    pub saved_images: AtomicU64,
    pub filtered_out_images: AtomicU64,
    pub dropped_frames: AtomicU64,
    pub duplicate_frames: AtomicU64,
    pub processing_errors: AtomicU64,
    pub queue_size: AtomicUsize,
    pub queue_capacity: AtomicUsize,
    frame_timestamps: Mutex<VecDeque<Instant>>,
    disk_writes: Mutex<VecDeque<(Instant, u64)>>,
    capture_latency: Mutex<LatencyWindow>,
    crop_latency: Mutex<LatencyWindow>,
    inference_latency: Mutex<LatencyWindow>,
    png_encode_latency: Mutex<LatencyWindow>,
    active_ep: Mutex<String>,
    active_backend: Mutex<String>,
}

impl PipelineMetrics {
    pub fn new(queue_capacity: usize) -> Self {
        Self {
            captured_frames: AtomicU64::new(0),
            saved_images: AtomicU64::new(0),
            filtered_out_images: AtomicU64::new(0),
            dropped_frames: AtomicU64::new(0),
            duplicate_frames: AtomicU64::new(0),
            processing_errors: AtomicU64::new(0),
            queue_size: AtomicUsize::new(0),
            queue_capacity: AtomicUsize::new(queue_capacity),
            frame_timestamps: Mutex::new(VecDeque::with_capacity(256)),
            disk_writes: Mutex::new(VecDeque::with_capacity(256)),
            capture_latency: Mutex::new(LatencyWindow::new(256)),
            crop_latency: Mutex::new(LatencyWindow::new(256)),
            inference_latency: Mutex::new(LatencyWindow::new(256)),
            png_encode_latency: Mutex::new(LatencyWindow::new(256)),
            active_ep: Mutex::new("Not Loaded".to_string()),
            active_backend: Mutex::new("Idle".to_string()),
        }
    }

    pub fn reset_session_counters(&self) {
        self.captured_frames.store(0, Ordering::Relaxed);
        self.saved_images.store(0, Ordering::Relaxed);
        self.filtered_out_images.store(0, Ordering::Relaxed);
        self.dropped_frames.store(0, Ordering::Relaxed);
        self.duplicate_frames.store(0, Ordering::Relaxed);
        self.processing_errors.store(0, Ordering::Relaxed);
        self.queue_size.store(0, Ordering::Relaxed);
        self.frame_timestamps.lock().clear();
        self.disk_writes.lock().clear();
        self.capture_latency.lock().clear();
        self.crop_latency.lock().clear();
        self.inference_latency.lock().clear();
        self.png_encode_latency.lock().clear();
    }

    pub fn record_captured_frame(&self, capture_dur: Duration, crop_dur: Duration) {
        self.captured_frames.fetch_add(1, Ordering::Relaxed);
        let now = Instant::now();
        {
            let mut ts = self.frame_timestamps.lock();
            ts.push_back(now);
            let cutoff = now - Duration::from_secs(2);
            while ts.front().is_some_and(|&t| t < cutoff) {
                ts.pop_front();
            }
        }
        self.capture_latency.lock().push(capture_dur);
        self.crop_latency.lock().push(crop_dur);
    }

    pub fn record_inference_latency(&self, dur: Duration) {
        self.inference_latency.lock().push(dur);
    }

    pub fn record_png_encode_latency(&self, dur: Duration) {
        self.png_encode_latency.lock().push(dur);
    }

    pub fn record_saved_bytes(&self, bytes: u64) {
        self.saved_images.fetch_add(1, Ordering::Relaxed);
        let now = Instant::now();
        let mut writes = self.disk_writes.lock();
        writes.push_back((now, bytes));
        let cutoff = now - Duration::from_secs(3);
        while writes.front().is_some_and(|&(t, _)| t < cutoff) {
            writes.pop_front();
        }
    }

    pub fn set_active_ep(&self, ep: impl Into<String>) {
        *self.active_ep.lock() = ep.into();
    }

    pub fn set_active_backend(&self, backend: impl Into<String>) {
        *self.active_backend.lock() = backend.into();
    }

    pub fn current_fps(&self) -> f64 {
        let now = Instant::now();
        let mut ts = self.frame_timestamps.lock();
        let cutoff = now - Duration::from_secs(2);
        while ts.front().is_some_and(|&t| t < cutoff) {
            ts.pop_front();
        }
        let count = ts.len();
        if count < 2 {
            return count as f64 / 2.0;
        }
        let span = now
            .saturating_duration_since(*ts.front().unwrap())
            .as_secs_f64();
        if span <= 0.05 {
            0.0
        } else {
            (count as f64 - 1.0) / span
        }
    }

    pub fn disk_throughput_mb_s(&self) -> f64 {
        let now = Instant::now();
        let mut writes = self.disk_writes.lock();
        let cutoff = now - Duration::from_secs(3);
        while writes.front().is_some_and(|&(t, _)| t < cutoff) {
            writes.pop_front();
        }
        if writes.is_empty() {
            return 0.0;
        }
        let total_bytes: u64 = writes.iter().map(|&(_, b)| b).sum();
        let span = now
            .saturating_duration_since(writes.front().unwrap().0)
            .as_secs_f64()
            .max(1.0);
        (total_bytes as f64 / (1024.0 * 1024.0)) / span
    }

    pub fn snapshot(
        &self,
        target_fps: f64,
        system: &mut SystemTelemetry,
        disk_path: &Path,
    ) -> TelemetrySnapshot {
        let sys_snap = system.sample(disk_path);
        TelemetrySnapshot {
            current_fps: self.current_fps(),
            target_fps,
            captured_frames: self.captured_frames.load(Ordering::Relaxed),
            saved_images: self.saved_images.load(Ordering::Relaxed),
            filtered_out_images: self.filtered_out_images.load(Ordering::Relaxed),
            dropped_frames: self.dropped_frames.load(Ordering::Relaxed),
            duplicate_frames: self.duplicate_frames.load(Ordering::Relaxed),
            processing_errors: self.processing_errors.load(Ordering::Relaxed),
            queue_size: self.queue_size.load(Ordering::Relaxed),
            queue_capacity: self.queue_capacity.load(Ordering::Relaxed),
            capture_latency: self.capture_latency.lock().summary(),
            crop_latency: self.crop_latency.lock().summary(),
            inference_latency: self.inference_latency.lock().summary(),
            png_encode_latency: self.png_encode_latency.lock().summary(),
            disk_throughput_mb_s: self.disk_throughput_mb_s(),
            cpu_usage_pct: sys_snap.cpu_usage_pct,
            gpu_usage_pct: sys_snap.gpu_usage_pct,
            ram_used_mb: sys_snap.ram_used_mb,
            ram_total_mb: sys_snap.ram_total_mb,
            process_ram_mb: sys_snap.process_ram_mb,
            vram_used_mb: sys_snap.vram_used_mb,
            vram_budget_mb: sys_snap.vram_budget_mb,
            available_disk_mb: sys_snap.available_disk_mb,
            active_execution_provider: self.active_ep.lock().clone(),
            active_capture_backend: self.active_backend.lock().clone(),
        }
    }
}

pub struct SystemSample {
    pub cpu_usage_pct: Option<f32>,
    pub gpu_usage_pct: Option<f64>,
    pub ram_used_mb: f64,
    pub ram_total_mb: f64,
    pub process_ram_mb: f64,
    pub vram_used_mb: Option<f64>,
    pub vram_budget_mb: Option<f64>,
    pub available_disk_mb: Option<u64>,
}

struct PdhGpuMonitor {
    query: isize,
    counter: isize,
    primed: bool,
}

impl PdhGpuMonitor {
    fn try_new() -> Option<Self> {
        // PDH GPU Engine counter measures real Windows WDDM GPU utilization without vendor lock-in.
        unsafe {
            let mut query = std::mem::zeroed();
            if PdhOpenQueryW(None, 0, &mut query) != 0 {
                return None;
            }
            let path = HSTRING::from("\\GPU Engine(*)\\Utilization Percentage");
            let mut counter = std::mem::zeroed();
            if PdhAddEnglishCounterW(query, &path, 0, &mut counter) != 0 {
                let _ = PdhCloseQuery(query);
                return None;
            }
            let _ = PdhCollectQueryData(query);
            Some(Self {
                query: query.0 as isize,
                counter: counter.0 as isize,
                primed: true,
            })
        }
    }

    fn sample(&mut self) -> Option<f64> {
        if !self.primed {
            return None;
        }
        unsafe {
            let query = windows::Win32::System::Performance::PDH_HQUERY(self.query as *mut _);
            let counter = windows::Win32::System::Performance::PDH_HCOUNTER(self.counter as *mut _);
            if PdhCollectQueryData(query) != 0 {
                return None;
            }
            let mut value = PDH_FMT_COUNTERVALUE::default();
            if PdhGetFormattedCounterValue(counter, PDH_FMT_DOUBLE, None, &mut value) != 0 {
                return None;
            }
            let v = value.Anonymous.doubleValue;
            if v.is_finite() {
                Some(v.clamp(0.0, 100.0))
            } else {
                None
            }
        }
    }
}

impl Drop for PdhGpuMonitor {
    fn drop(&mut self) {
        unsafe {
            let query = windows::Win32::System::Performance::PDH_HQUERY(self.query as *mut _);
            let _ = PdhCloseQuery(query);
        }
    }
}

pub struct SystemTelemetry {
    sys: System,
    pid: Pid,
    pdh_gpu: Option<PdhGpuMonitor>,
    gpu_index: u32,
}

impl SystemTelemetry {
    pub fn new(gpu_index: u32) -> Self {
        let mut sys = System::new();
        sys.refresh_cpu_usage();
        sys.refresh_memory();
        let pid = Pid::from_u32(std::process::id());
        let pdh_gpu = PdhGpuMonitor::try_new();
        Self {
            sys,
            pid,
            pdh_gpu,
            gpu_index,
        }
    }

    pub fn set_gpu_index(&mut self, gpu_index: u32) {
        self.gpu_index = gpu_index;
    }

    pub fn sample(&mut self, disk_path: &Path) -> SystemSample {
        self.sys.refresh_cpu_usage();
        self.sys.refresh_memory();
        self.sys
            .refresh_processes(ProcessesToUpdate::Some(&[self.pid]), true);

        let cpu = self.sys.global_cpu_usage();
        let cpu_usage_pct = if cpu.is_finite() { Some(cpu) } else { None };
        let ram_used_mb = self.sys.used_memory() as f64 / (1024.0 * 1024.0);
        let ram_total_mb = self.sys.total_memory() as f64 / (1024.0 * 1024.0);
        let process_ram_mb = self
            .sys
            .process(self.pid)
            .map(|p| p.memory() as f64 / (1024.0 * 1024.0))
            .unwrap_or(0.0);

        let (vram_used_mb, vram_budget_mb) = query_dxgi_vram_mb(self.gpu_index);
        let gpu_usage_pct = self.pdh_gpu.as_mut().and_then(|m| m.sample());
        let available_disk_mb = query_available_disk_mb(disk_path);

        SystemSample {
            cpu_usage_pct,
            gpu_usage_pct,
            ram_used_mb,
            ram_total_mb,
            process_ram_mb,
            vram_used_mb,
            vram_budget_mb,
            available_disk_mb,
        }
    }
}

pub fn query_available_disk_mb(path: &Path) -> Option<u64> {
    let mut probe = path.to_path_buf();
    while !probe.exists() {
        if !probe.pop() {
            break;
        }
    }
    let query_path = if probe.as_os_str().is_empty() {
        Path::new(".")
    } else {
        probe.as_path()
    };
    let wide = HSTRING::from(query_path.as_os_str());
    let mut free_bytes_available = 0u64;
    let ok = unsafe { GetDiskFreeSpaceExW(&wide, Some(&mut free_bytes_available), None, None) };
    if ok.is_ok() {
        Some(free_bytes_available / (1024 * 1024))
    } else {
        None
    }
}

pub fn query_dxgi_vram_mb(adapter_index: u32) -> (Option<f64>, Option<f64>) {
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else {
            return (None, None);
        };
        let Ok(adapter) = factory.EnumAdapters1(adapter_index) else {
            return (None, None);
        };
        let Ok(adapter3) = adapter.cast::<IDXGIAdapter3>() else {
            return (None, None);
        };
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        if adapter3
            .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
            .is_ok()
        {
            let used = info.CurrentUsage as f64 / (1024.0 * 1024.0);
            let budget = info.Budget as f64 / (1024.0 * 1024.0);
            (Some(used), Some(budget))
        } else {
            (None, None)
        }
    }
}

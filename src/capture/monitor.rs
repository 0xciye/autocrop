use windows::Win32::Foundation::{LPARAM, RECT};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
use windows::Win32::Graphics::Gdi::{
    DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplayMonitors, EnumDisplaySettingsW, GetMonitorInfoW,
    HDC, HMONITOR, MONITORINFOEXW,
};
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForMonitor, MDT_EFFECTIVE_DPI,
    SetProcessDpiAwarenessContext,
};
use windows::core::{BOOL, PCWSTR};

use crate::error::{AppError, Result};

#[derive(Debug, Clone)]
pub struct MonitorInfo {
    pub id: String,
    pub display_name: String,
    pub device_name: String,
    pub hmonitor_raw: isize,
    pub physical_width: u32,
    pub physical_height: u32,
    pub origin_x: i32,
    pub origin_y: i32,
    pub dpi_x: u32,
    pub dpi_scale: f32,
    pub is_primary: bool,
    pub dxgi_adapter_index: Option<u32>,
    pub dxgi_output_index: Option<u32>,
}

impl MonitorInfo {
    pub fn hmonitor(&self) -> HMONITOR {
        HMONITOR(self.hmonitor_raw as *mut _)
    }

    pub fn label(&self) -> String {
        let primary_tag = if self.is_primary { " [Primary]" } else { "" };
        format!(
            "{}{} ({}x{} @ {:.0}%)",
            self.display_name,
            primary_tag,
            self.physical_width,
            self.physical_height,
            self.dpi_scale * 100.0
        )
    }
}

pub fn enable_per_monitor_dpi_awareness() {
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
}

pub fn enumerate_monitors() -> Result<Vec<MonitorInfo>> {
    let mut monitors: Vec<MonitorInfo> = Vec::new();
    let ptr = &mut monitors as *mut Vec<MonitorInfo>;

    unsafe extern "system" fn enum_proc(
        hmonitor: HMONITOR,
        _hdc: HDC,
        _rect: *mut RECT,
        lparam: LPARAM,
    ) -> BOOL {
        let list = unsafe { &mut *(lparam.0 as *mut Vec<MonitorInfo>) };
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;

        if unsafe { GetMonitorInfoW(hmonitor, &mut info.monitorInfo as *mut _ as *mut _) }.as_bool()
        {
            let device_len = info
                .szDevice
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(info.szDevice.len());
            let device_name = String::from_utf16_lossy(&info.szDevice[..device_len]);
            let is_primary = (info.monitorInfo.dwFlags & 1) != 0;

            let mut devmode = DEVMODEW {
                dmSize: std::mem::size_of::<DEVMODEW>() as u16,
                ..Default::default()
            };
            let (physical_width, physical_height) = if unsafe {
                EnumDisplaySettingsW(
                    PCWSTR(info.szDevice.as_ptr()),
                    ENUM_CURRENT_SETTINGS,
                    &mut devmode,
                )
            }
            .as_bool()
            {
                (devmode.dmPelsWidth, devmode.dmPelsHeight)
            } else {
                let r = info.monitorInfo.rcMonitor;
                (
                    (r.right - r.left).max(1) as u32,
                    (r.bottom - r.top).max(1) as u32,
                )
            };

            let mut dpi_x = 96u32;
            let mut dpi_y = 96u32;
            let _ =
                unsafe { GetDpiForMonitor(hmonitor, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y) };
            let dpi_scale = (dpi_x as f32) / 96.0;

            let idx = list.len() + 1;
            let display_name = format!("Display {idx}");
            list.push(MonitorInfo {
                id: device_name.clone(),
                display_name,
                device_name,
                hmonitor_raw: hmonitor.0 as isize,
                physical_width,
                physical_height,
                origin_x: info.monitorInfo.rcMonitor.left,
                origin_y: info.monitorInfo.rcMonitor.top,
                dpi_x,
                dpi_scale,
                is_primary,
                dxgi_adapter_index: None,
                dxgi_output_index: None,
            });
        }
        BOOL(1)
    }

    let ok = unsafe { EnumDisplayMonitors(None, None, Some(enum_proc), LPARAM(ptr as isize)) };
    if !ok.as_bool() && monitors.is_empty() {
        return Err(AppError::Capture("EnumDisplayMonitors failed".to_string()));
    }

    attach_dxgi_indices(&mut monitors);

    // Keep primary monitor first for predictable default selection.
    monitors.sort_by_key(|m| (!m.is_primary, m.device_name.clone()));
    for (i, m) in monitors.iter_mut().enumerate() {
        m.display_name = format!("Display {}", i + 1);
    }

    Ok(monitors)
}

pub fn select_monitor(monitors: &[MonitorInfo], preferred_id: Option<&str>) -> Result<MonitorInfo> {
    if let Some(id) = preferred_id
        && let Some(found) = monitors.iter().find(|m| m.id == id)
    {
        return Ok(found.clone());
    }
    monitors
        .iter()
        .find(|m| m.is_primary)
        .or_else(|| monitors.first())
        .cloned()
        .ok_or_else(|| AppError::MonitorNotFound("No active display monitor found".to_string()))
}

fn attach_dxgi_indices(monitors: &mut [MonitorInfo]) {
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else {
            return;
        };
        let mut adapter_idx = 0u32;
        while let Ok(adapter) = factory.EnumAdapters1(adapter_idx) {
            let mut output_idx = 0u32;
            while let Ok(output) = adapter.EnumOutputs(output_idx) {
                if let Ok(desc) = output.GetDesc() {
                    let hmon = desc.Monitor.0 as isize;
                    if let Some(m) = monitors.iter_mut().find(|m| m.hmonitor_raw == hmon) {
                        m.dxgi_adapter_index = Some(adapter_idx);
                        m.dxgi_output_index = Some(output_idx);
                    }
                }
                output_idx += 1;
            }
            adapter_idx += 1;
        }
    }
}

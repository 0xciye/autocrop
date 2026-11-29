use windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_11_0,
    D3D_FEATURE_LEVEL_11_1,
};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION, D3D11CreateDevice, ID3D11Device,
    ID3D11DeviceContext, ID3D11Multithread,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIAdapter1, IDXGIDevice,
    IDXGIFactory1,
};
use windows::Win32::System::WinRT::Direct3D11::CreateDirect3D11DeviceFromDXGIDevice;
use windows::core::Interface;

use crate::error::{AppError, Result};

#[derive(Debug, Clone)]
pub struct GpuAdapterInfo {
    pub index: u32,
    pub name: String,
    pub vendor_id: u32,
    pub dedicated_vram_mb: u64,
    pub is_software: bool,
}

impl GpuAdapterInfo {
    pub fn vendor_name(&self) -> &'static str {
        match self.vendor_id {
            0x10DE => "NVIDIA",
            0x1002 | 0x1022 => "AMD",
            0x8086 => "Intel",
            0x1414 => "Microsoft",
            _ => "Other",
        }
    }
}

pub fn enumerate_gpu_adapters() -> Vec<GpuAdapterInfo> {
    let mut adapters = Vec::new();
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else {
            return adapters;
        };
        let mut idx = 0u32;
        while let Ok(adapter) = factory.EnumAdapters1(idx) {
            if let Ok(desc) = adapter.GetDesc1() {
                let name = utf16_null_terminated(&desc.Description);
                let is_software = (desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0;
                adapters.push(GpuAdapterInfo {
                    index: idx,
                    name,
                    vendor_id: desc.VendorId,
                    dedicated_vram_mb: (desc.DedicatedVideoMemory as u64) / (1024 * 1024),
                    is_software,
                });
            }
            idx += 1;
        }
    }
    adapters
}

fn utf16_null_terminated(buf: &[u16]) -> String {
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..len]).trim().to_string()
}

pub struct D3D11GpuContext {
    pub device: ID3D11Device,
    pub context: ID3D11DeviceContext,
    pub adapter_name: String,
    pub adapter_index: u32,
}

impl D3D11GpuContext {
    pub fn new(preferred_adapter_index: Option<u32>) -> Result<Self> {
        let mut selected_adapter: Option<IDXGIAdapter1> = None;
        let mut adapter_name = "Default Hardware GPU".to_string();
        let mut adapter_index = 0u32;

        unsafe {
            if let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() {
                let target_idx = preferred_adapter_index.unwrap_or(0);
                if let Ok(adapter) = factory.EnumAdapters1(target_idx) {
                    if let Ok(desc) = adapter.GetDesc1() {
                        adapter_name = adapter_display_name(&desc);
                        adapter_index = target_idx;
                    }
                    selected_adapter = Some(adapter);
                } else if let Ok(adapter) = factory.EnumAdapters1(0) {
                    if let Ok(desc) = adapter.GetDesc1() {
                        adapter_name = adapter_display_name(&desc);
                        adapter_index = 0;
                    }
                    selected_adapter = Some(adapter);
                }
            }

            let feature_levels = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0];
            let mut device = None;
            let mut context = None;
            let mut chosen_level = D3D_FEATURE_LEVEL::default();

            let (adapter_ref, driver_type) = match selected_adapter.as_ref() {
                Some(a) => (Some(a.cast()?), D3D_DRIVER_TYPE_UNKNOWN),
                None => (None, D3D_DRIVER_TYPE_HARDWARE),
            };

            D3D11CreateDevice(
                adapter_ref.as_ref(),
                driver_type,
                windows::Win32::Foundation::HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                Some(&feature_levels),
                D3D11_SDK_VERSION,
                Some(&mut device),
                Some(&mut chosen_level),
                Some(&mut context),
            )
            .map_err(|e| AppError::Graphics(format!("D3D11CreateDevice failed: {e}")))?;

            let device = device.ok_or_else(|| {
                AppError::Graphics("D3D11CreateDevice returned null device".to_string())
            })?;
            let context = context.ok_or_else(|| {
                AppError::Graphics("D3D11CreateDevice returned null context".to_string())
            })?;

            // WGC free-threaded callbacks and capture loops share this immediate context.
            if let Ok(mt) = context.cast::<ID3D11Multithread>() {
                let _ = mt.SetMultithreadProtected(true);
            }

            Ok(Self {
                device,
                context,
                adapter_name,
                adapter_index,
            })
        }
    }

    pub fn create_winrt_device(&self) -> Result<IDirect3DDevice> {
        unsafe {
            let dxgi_device: IDXGIDevice = self.device.cast()?;
            let inspectable = CreateDirect3D11DeviceFromDXGIDevice(&dxgi_device)?;
            let winrt_device: IDirect3DDevice = inspectable.cast()?;
            Ok(winrt_device)
        }
    }

    pub fn check_device_health(&self) -> Result<()> {
        let reason = unsafe { self.device.GetDeviceRemovedReason() };
        if let Err(err) = reason {
            return Err(AppError::DeviceLost(format!(
                "D3D11 device removed/reset: {err}"
            )));
        }
        Ok(())
    }
}

fn adapter_display_name(desc: &DXGI_ADAPTER_DESC1) -> String {
    utf16_null_terminated(&desc.Description)
}

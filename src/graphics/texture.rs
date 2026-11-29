use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use crossbeam_channel::{Receiver, Sender, bounded};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS, D3D11_BUFFER_DESC,
    D3D11_CPU_ACCESS_READ, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_RESOURCE_MISC_FLAG,
    D3D11_SUBRESOURCE_DATA, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11_USAGE_STAGING,
    ID3D11Buffer, ID3D11ComputeShader, ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D,
    ID3D11UnorderedAccessView,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R10G10B10A2_UNORM,
    DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC,
};
use windows::core::{PCSTR, s};

use crate::error::{AppError, Result};
use crate::graphics::crop::CenterCropRect;

const HDR_CROP_CS_HLSL: &str = r#"
Texture2D<float4> SrcTex : register(t0);
RWTexture2D<unorm float4> DstTex : register(u0);

cbuffer CropParams : register(b0) {
    uint OffsetX;
    uint OffsetY;
    uint CropSize;
    uint IsFloatHdr;
};

float3 linear_to_srgb(float3 c) {
    c = saturate(c);
    float3 low = c * 12.92;
    float3 high = 1.055 * pow(max(c, 1e-6), 1.0 / 2.4) - 0.055;
    return lerp(high, low, step(c, 0.0031308));
}

[numthreads(16, 16, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= CropSize || tid.y >= CropSize) return;
    float4 px = SrcTex.Load(int3(OffsetX + tid.x, OffsetY + tid.y, 0));
    float3 rgb = max(px.rgb, 0.0);
    if (IsFloatHdr != 0) {
        // scRGB white is 1.0 (80 nits); Reinhard roll-off preserves bright HDR highlights.
        rgb = rgb / (1.0 + rgb);
        rgb = linear_to_srgb(rgb);
    }
    DstTex[tid.xy] = float4(saturate(rgb), 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct HdrCropConstants {
    offset_x: u32,
    offset_y: u32,
    crop_size: u32,
    is_float_hdr: u32,
}

/// Fixed-capacity buffer pool that eliminates per-frame heap allocation in the capture hot path.
pub struct FrameBufferPool {
    tx: Sender<Vec<u8>>,
    rx: Receiver<Vec<u8>>,
    buffer_len: usize,
}

impl FrameBufferPool {
    pub fn new(capacity: usize, buffer_len: usize) -> Arc<Self> {
        let cap = capacity.max(2);
        let (tx, rx) = bounded(cap);
        for _ in 0..cap {
            let _ = tx.try_send(vec![0u8; buffer_len]);
        }
        Arc::new(Self { tx, rx, buffer_len })
    }

    pub fn acquire(self: &Arc<Self>) -> PooledFrameBuffer {
        let mut data = match self.rx.try_recv() {
            Ok(mut buf) => {
                if buf.len() != self.buffer_len {
                    buf.resize(self.buffer_len, 0);
                }
                buf
            }
            Err(_) => vec![0u8; self.buffer_len],
        };
        if data.len() != self.buffer_len {
            data.resize(self.buffer_len, 0);
        }
        PooledFrameBuffer {
            data: Some(data),
            pool: Arc::clone(self),
        }
    }

    pub fn buffer_len(&self) -> usize {
        self.buffer_len
    }
}

pub struct PooledFrameBuffer {
    data: Option<Vec<u8>>,
    pool: Arc<FrameBufferPool>,
}

impl PooledFrameBuffer {
    pub fn as_slice(&self) -> &[u8] {
        self.data.as_deref().unwrap_or(&[])
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.data.as_deref_mut().unwrap_or(&mut [])
    }
}

impl Deref for PooledFrameBuffer {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for PooledFrameBuffer {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl Drop for PooledFrameBuffer {
    fn drop(&mut self) {
        if let Some(buf) = self.data.take()
            && buf.capacity() >= self.pool.buffer_len
        {
            let _ = self.pool.tx.try_send(buf);
        }
    }
}

struct HdrConverterState {
    shader: ID3D11ComputeShader,
    cbuffer: ID3D11Buffer,
    uav_texture: ID3D11Texture2D,
    uav: ID3D11UnorderedAccessView,
    crop_size: u32,
}

/// Crops directly on GPU using D3D11 CopySubresourceRegion (SDR) or Compute Shader (HDR)
/// into a persistent CropSize x CropSize staging texture, never copying the full monitor to CPU.
pub struct GpuCenterCropper {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    staging_texture: ID3D11Texture2D,
    staging_format: DXGI_FORMAT,
    crop_size: u32,
    hdr_state: Option<HdrConverterState>,
}

impl GpuCenterCropper {
    pub fn new(device: ID3D11Device, context: ID3D11DeviceContext, crop_size: u32) -> Result<Self> {
        let staging_format = DXGI_FORMAT_B8G8R8A8_UNORM;
        let staging_texture = create_staging_texture(&device, crop_size, staging_format)?;
        Ok(Self {
            device,
            context,
            staging_texture,
            staging_format,
            crop_size,
            hdr_state: None,
        })
    }

    pub fn crop_size(&self) -> u32 {
        self.crop_size
    }

    pub fn resize_crop(&mut self, new_crop_size: u32) -> Result<()> {
        if new_crop_size == self.crop_size {
            return Ok(());
        }
        self.staging_texture =
            create_staging_texture(&self.device, new_crop_size, self.staging_format)?;
        self.crop_size = new_crop_size;
        self.hdr_state = None;
        Ok(())
    }

    /// Crops the center square on GPU and reads only the cropped CropSize x CropSize pixels into `dst_rgb`.
    pub fn crop_to_rgb24(
        &mut self,
        src_texture: &ID3D11Texture2D,
        dst_rgb: &mut [u8],
    ) -> Result<CenterCropRect> {
        let mut src_desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { src_texture.GetDesc(&mut src_desc) };

        let rect = CenterCropRect::compute(src_desc.Width, src_desc.Height, self.crop_size)?;
        let expected_bytes = (self.crop_size as usize) * (self.crop_size as usize) * 3;
        if dst_rgb.len() < expected_bytes {
            return Err(AppError::Graphics(format!(
                "Destination RGB buffer too small: got {}, need {expected_bytes}",
                dst_rgb.len()
            )));
        }

        let src_format = src_desc.Format;
        let is_bgra_output = match src_format {
            DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => {
                self.ensure_staging_format(src_format)?;
                let crop_box = rect.to_d3d11_box();
                unsafe {
                    self.context.CopySubresourceRegion(
                        &self.staging_texture,
                        0,
                        0,
                        0,
                        0,
                        src_texture,
                        0,
                        Some(&crop_box),
                    );
                }
                true
            }
            DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => {
                self.ensure_staging_format(src_format)?;
                let crop_box = rect.to_d3d11_box();
                unsafe {
                    self.context.CopySubresourceRegion(
                        &self.staging_texture,
                        0,
                        0,
                        0,
                        0,
                        src_texture,
                        0,
                        Some(&crop_box),
                    );
                }
                false
            }
            DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R10G10B10A2_UNORM => {
                self.crop_hdr_on_gpu(
                    src_texture,
                    rect,
                    src_format == DXGI_FORMAT_R16G16B16A16_FLOAT,
                )?;
                false
            }
            other => {
                return Err(AppError::Graphics(format!(
                    "Unsupported capture texture DXGI format: {}",
                    other.0
                )));
            }
        };

        self.read_staging_into_rgb24(dst_rgb, is_bgra_output)?;
        Ok(rect)
    }

    fn ensure_staging_format(&mut self, format: DXGI_FORMAT) -> Result<()> {
        if self.staging_format == format {
            return Ok(());
        }
        self.staging_texture = create_staging_texture(&self.device, self.crop_size, format)?;
        self.staging_format = format;
        Ok(())
    }

    fn ensure_hdr_state(&mut self) -> Result<&HdrConverterState> {
        if self
            .hdr_state
            .as_ref()
            .is_some_and(|s| s.crop_size == self.crop_size)
        {
            return Ok(self.hdr_state.as_ref().unwrap());
        }

        unsafe {
            let mut blob = None;
            let mut err_blob = None;
            let compile_res = D3DCompile(
                HDR_CROP_CS_HLSL.as_ptr() as *const _,
                HDR_CROP_CS_HLSL.len(),
                PCSTR::null(),
                None,
                None,
                s!("main"),
                s!("cs_5_0"),
                0,
                0,
                &mut blob,
                Some(&mut err_blob),
            );
            if let Err(err) = compile_res {
                let msg = err_blob
                    .map(|b| {
                        let slice = std::slice::from_raw_parts(
                            b.GetBufferPointer() as *const u8,
                            b.GetBufferSize(),
                        );
                        String::from_utf8_lossy(slice).into_owned()
                    })
                    .unwrap_or_else(|| err.to_string());
                return Err(AppError::Graphics(format!(
                    "HDR compute shader compilation failed: {msg}"
                )));
            }
            let blob = blob.ok_or_else(|| {
                AppError::Graphics("D3DCompile succeeded without bytecode".to_string())
            })?;
            let bytecode = std::slice::from_raw_parts(
                blob.GetBufferPointer() as *const u8,
                blob.GetBufferSize(),
            );
            let mut shader = None;
            self.device
                .CreateComputeShader(bytecode, None, Some(&mut shader))?;
            let shader = shader.ok_or_else(|| {
                AppError::Graphics("CreateComputeShader returned null".to_string())
            })?;

            let cbuf_desc = D3D11_BUFFER_DESC {
                ByteWidth: std::mem::size_of::<HdrCropConstants>() as u32,
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: windows::Win32::Graphics::Direct3D11::D3D11_BIND_CONSTANT_BUFFER.0
                    as u32,
                ..Default::default()
            };
            let init_consts = HdrCropConstants {
                offset_x: 0,
                offset_y: 0,
                crop_size: self.crop_size,
                is_float_hdr: 1,
            };
            let init_data = D3D11_SUBRESOURCE_DATA {
                pSysMem: (&init_consts as *const HdrCropConstants).cast(),
                ..Default::default()
            };
            let mut cbuffer = None;
            self.device
                .CreateBuffer(&cbuf_desc, Some(&init_data), Some(&mut cbuffer))?;
            let cbuffer = cbuffer.ok_or_else(|| {
                AppError::Graphics("CreateBuffer returned null for HDR constants".to_string())
            })?;

            let uav_desc = D3D11_TEXTURE2D_DESC {
                Width: self.crop_size,
                Height: self.crop_size,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: (D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE).0 as u32,
                CPUAccessFlags: 0,
                MiscFlags: D3D11_RESOURCE_MISC_FLAG(0).0 as u32,
            };
            let mut uav_texture = None;
            self.device
                .CreateTexture2D(&uav_desc, None, Some(&mut uav_texture))?;
            let uav_texture = uav_texture.ok_or_else(|| {
                AppError::Graphics("CreateTexture2D returned null for HDR UAV target".to_string())
            })?;

            let mut uav = None;
            self.device
                .CreateUnorderedAccessView(&uav_texture, None, Some(&mut uav))?;
            let uav = uav.ok_or_else(|| {
                AppError::Graphics("CreateUnorderedAccessView returned null".to_string())
            })?;

            self.hdr_state = Some(HdrConverterState {
                shader,
                cbuffer,
                uav_texture,
                uav,
                crop_size: self.crop_size,
            });
            Ok(self.hdr_state.as_ref().unwrap())
        }
    }

    fn crop_hdr_on_gpu(
        &mut self,
        src_texture: &ID3D11Texture2D,
        rect: CenterCropRect,
        is_float_hdr: bool,
    ) -> Result<()> {
        self.ensure_staging_format(DXGI_FORMAT_R8G8B8A8_UNORM)?;
        self.ensure_hdr_state()?;
        let state = self.hdr_state.as_ref().unwrap();

        unsafe {
            let mut srv = None;
            self.device
                .CreateShaderResourceView(src_texture, None, Some(&mut srv))?;
            let srv = srv.ok_or_else(|| {
                AppError::Graphics("CreateShaderResourceView failed for HDR frame".to_string())
            })?;

            let consts = HdrCropConstants {
                offset_x: rect.left,
                offset_y: rect.top,
                crop_size: self.crop_size,
                is_float_hdr: u32::from(is_float_hdr),
            };
            self.context.UpdateSubresource(
                &state.cbuffer,
                0,
                None,
                (&consts as *const HdrCropConstants).cast(),
                0,
                0,
            );

            self.context.CSSetShader(&state.shader, None);
            self.context
                .CSSetConstantBuffers(0, Some(&[Some(state.cbuffer.clone())]));
            self.context.CSSetShaderResources(0, Some(&[Some(srv)]));
            self.context
                .CSSetUnorderedAccessViews(0, 1, Some(&Some(state.uav.clone())), None);

            let groups = self.crop_size.div_ceil(16);
            self.context.Dispatch(groups, groups, 1);

            // Unbind SRV/UAV immediately so WGC/DXGI can reuse the source texture without hazard.
            self.context.CSSetShaderResources(0, Some(&[None]));
            self.context
                .CSSetUnorderedAccessViews(0, 1, Some(&None), None);
            self.context
                .CopyResource(&self.staging_texture, &state.uav_texture);
        }
        Ok(())
    }

    fn read_staging_into_rgb24(&self, dst_rgb: &mut [u8], is_bgra: bool) -> Result<()> {
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        unsafe {
            self.context
                .Map(
                    &self.staging_texture,
                    0,
                    D3D11_MAP_READ,
                    0,
                    Some(&mut mapped),
                )
                .map_err(|e| {
                    if let Err(dev_err) = self.device.GetDeviceRemovedReason() {
                        AppError::DeviceLost(format!("Staging map failed (device lost): {dev_err}"))
                    } else {
                        AppError::Graphics(format!("Failed to map staging texture: {e}"))
                    }
                })?;
        }

        let size = self.crop_size as usize;
        let pitch = mapped.RowPitch as usize;
        let src_base = mapped.pData as *const u8;

        if src_base.is_null() {
            unsafe { self.context.Unmap(&self.staging_texture, 0) };
            return Err(AppError::Graphics(
                "Mapped staging pointer was null".to_string(),
            ));
        }

        if is_bgra {
            for y in 0..size {
                let src_row =
                    unsafe { std::slice::from_raw_parts(src_base.add(y * pitch), size * 4) };
                let dst_row = &mut dst_rgb[y * size * 3..(y + 1) * size * 3];
                bgra_row_to_rgb(src_row, dst_row);
            }
        } else {
            for y in 0..size {
                let src_row =
                    unsafe { std::slice::from_raw_parts(src_base.add(y * pitch), size * 4) };
                let dst_row = &mut dst_rgb[y * size * 3..(y + 1) * size * 3];
                rgba_row_to_rgb(src_row, dst_row);
            }
        }

        unsafe { self.context.Unmap(&self.staging_texture, 0) };
        Ok(())
    }
}

#[inline]
pub fn bgra_row_to_rgb(src_bgra: &[u8], dst_rgb: &mut [u8]) {
    for (src, dst) in src_bgra
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst_rgb.as_chunks_mut::<3>().0.iter_mut())
    {
        dst[0] = src[2];
        dst[1] = src[1];
        dst[2] = src[0];
    }
}

#[inline]
pub fn rgba_row_to_rgb(src_rgba: &[u8], dst_rgb: &mut [u8]) {
    for (src, dst) in src_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst_rgb.as_chunks_mut::<3>().0.iter_mut())
    {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    }
}

fn create_staging_texture(
    device: &ID3D11Device,
    crop_size: u32,
    format: DXGI_FORMAT,
) -> Result<ID3D11Texture2D> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: crop_size,
        Height: crop_size,
        MipLevels: 1,
        ArraySize: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_STAGING,
        BindFlags: 0,
        CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
        MiscFlags: 0,
    };
    let mut texture = None;
    unsafe {
        device
            .CreateTexture2D(&desc, None, Some(&mut texture))
            .map_err(|e| AppError::Graphics(format!("Failed to create staging texture: {e}")))?;
    }
    texture.ok_or_else(|| {
        AppError::Graphics("CreateTexture2D returned null staging texture".to_string())
    })
}

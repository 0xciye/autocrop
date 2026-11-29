use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use png::{
    BitDepth, ColorType, Compression, Decoder, DeflateCompression, Encoder, Filter, Transformations,
};
use windows::Win32::Foundation::HGLOBAL;
use windows::Win32::Graphics::Imaging::{
    CLSID_WICImagingFactory, GUID_ContainerFormatPng, GUID_WICPixelFormat24bppBGR,
    GUID_WICPixelFormat24bppRGB, IWICImagingFactory, WICBitmapEncoderNoCache,
};
use windows::Win32::System::Com::StructuredStorage::CreateStreamOnHGlobal;
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, IStream,
    STATFLAG_NONAME, STATSTG, STREAM_SEEK_SET,
};

use crate::config::{PngCompressionLevel, PngEncoderBackend};
use crate::error::{AppError, Result};

#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgb24: Vec<u8>,
}

pub fn encode_rgb24_png(
    rgb24: &[u8],
    width: u32,
    height: u32,
    compression: PngCompressionLevel,
    backend: PngEncoderBackend,
    out_buf: &mut Vec<u8>,
) -> Result<()> {
    let expected = (width as usize) * (height as usize) * 3;
    if rgb24.len() < expected {
        return Err(AppError::PngEncode(format!(
            "Input RGB buffer length {} is smaller than {}x{}x3 ({expected})",
            rgb24.len(),
            width,
            height
        )));
    }
    let pixels = &rgb24[..expected];
    out_buf.clear();

    match backend {
        PngEncoderBackend::NativePng => {
            encode_native_png(pixels, width, height, compression, out_buf)
        }
        PngEncoderBackend::WindowsImagingComponent => {
            encode_wic_png(pixels, width, height, out_buf)
        }
    }
}

pub fn encode_native_png(
    rgb24: &[u8],
    width: u32,
    height: u32,
    compression: PngCompressionLevel,
    out_buf: &mut Vec<u8>,
) -> Result<()> {
    let mut encoder = Encoder::new(out_buf, width, height);
    encoder.set_color(ColorType::Rgb);
    encoder.set_depth(BitDepth::Eight);

    match compression {
        PngCompressionLevel::Uncompressed => {
            encoder.set_deflate_compression(DeflateCompression::NoCompression);
            encoder.set_filter(Filter::NoFilter);
        }
        PngCompressionLevel::UltraFast => {
            encoder.set_deflate_compression(DeflateCompression::FdeflateUltraFast);
            encoder.set_filter(Filter::Sub);
        }
        PngCompressionLevel::Fast => {
            encoder.set_compression(Compression::Fast);
            encoder.set_filter(Filter::Sub);
        }
        PngCompressionLevel::Balanced => {
            encoder.set_compression(Compression::Balanced);
            encoder.set_filter(Filter::Adaptive);
        }
        PngCompressionLevel::High => {
            encoder.set_compression(Compression::High);
            encoder.set_filter(Filter::Adaptive);
        }
    }

    let mut writer = encoder
        .write_header()
        .map_err(|e| AppError::PngEncode(format!("PNG header error: {e}")))?;
    writer
        .write_image_data(rgb24)
        .map_err(|e| AppError::PngEncode(format!("PNG encode error: {e}")))?;
    writer
        .finish()
        .map_err(|e| AppError::PngEncode(format!("PNG finalize error: {e}")))?;
    Ok(())
}

/// Lossless PNG encoding via Windows Imaging Component (WIC) for native Windows comparison.
pub fn encode_wic_png(rgb24: &[u8], width: u32, height: u32, out_buf: &mut Vec<u8>) -> Result<()> {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);

        let factory: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)
                .map_err(|e| AppError::PngEncode(format!("WIC factory creation failed: {e}")))?;

        let stream: IStream = CreateStreamOnHGlobal(HGLOBAL::default(), true)
            .map_err(|e| AppError::PngEncode(format!("WIC stream creation failed: {e}")))?;

        let encoder = factory
            .CreateEncoder(&GUID_ContainerFormatPng, std::ptr::null())
            .map_err(|e| AppError::PngEncode(format!("WIC PNG encoder creation failed: {e}")))?;
        encoder
            .Initialize(&stream, WICBitmapEncoderNoCache)
            .map_err(|e| AppError::PngEncode(format!("WIC encoder initialize failed: {e}")))?;

        let mut frame = None;
        let mut props = None;
        encoder
            .CreateNewFrame(&mut frame, &mut props)
            .map_err(|e| AppError::PngEncode(format!("WIC CreateNewFrame failed: {e}")))?;
        let frame = frame
            .ok_or_else(|| AppError::PngEncode("WIC CreateNewFrame returned null".to_string()))?;

        frame
            .Initialize(props.as_ref())
            .map_err(|e| AppError::PngEncode(format!("WIC frame initialize failed: {e}")))?;
        frame
            .SetSize(width, height)
            .map_err(|e| AppError::PngEncode(format!("WIC SetSize failed: {e}")))?;

        let mut pixel_format = GUID_WICPixelFormat24bppRGB;
        frame
            .SetPixelFormat(&mut pixel_format)
            .map_err(|e| AppError::PngEncode(format!("WIC SetPixelFormat failed: {e}")))?;

        let stride = width * 3;
        if pixel_format == GUID_WICPixelFormat24bppBGR {
            // Windows WIC PNG encoder prefers 24bppBGR; swizzle RGB -> BGR to stay lossless.
            let mut bgr = vec![0u8; rgb24.len()];
            for (src, dst) in rgb24
                .as_chunks::<3>()
                .0
                .iter()
                .zip(bgr.as_chunks_mut::<3>().0.iter_mut())
            {
                dst[0] = src[2];
                dst[1] = src[1];
                dst[2] = src[0];
            }
            frame
                .WritePixels(height, stride, &bgr)
                .map_err(|e| AppError::PngEncode(format!("WIC WritePixels failed: {e}")))?;
        } else {
            frame
                .WritePixels(height, stride, rgb24)
                .map_err(|e| AppError::PngEncode(format!("WIC WritePixels failed: {e}")))?;
        }
        frame
            .Commit()
            .map_err(|e| AppError::PngEncode(format!("WIC frame Commit failed: {e}")))?;
        encoder
            .Commit()
            .map_err(|e| AppError::PngEncode(format!("WIC encoder Commit failed: {e}")))?;

        let mut stat = STATSTG::default();
        stream
            .Stat(&mut stat, STATFLAG_NONAME)
            .map_err(|e| AppError::PngEncode(format!("WIC stream Stat failed: {e}")))?;
        let size = stat.cbSize as usize;

        stream
            .Seek(0, STREAM_SEEK_SET, None)
            .map_err(|e| AppError::PngEncode(format!("WIC stream Seek failed: {e}")))?;

        out_buf.resize(size, 0);
        let mut read = 0u32;
        stream
            .Read(out_buf.as_mut_ptr().cast(), size as u32, Some(&mut read))
            .ok()
            .map_err(|e| AppError::PngEncode(format!("WIC stream Read failed: {e}")))?;
        out_buf.truncate(read as usize);
        Ok(())
    }
}

pub fn decode_png_rgb24(path: &Path) -> Result<DecodedImage> {
    let file = File::open(path).map_err(|e| AppError::PngDecode {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    let mut decoder = Decoder::new(BufReader::new(file));
    decoder.set_transformations(Transformations::EXPAND | Transformations::STRIP_16);

    let mut reader = decoder.read_info().map_err(|e| AppError::PngDecode {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;

    let mut raw = vec![0u8; reader.output_buffer_size().unwrap_or(0)];
    let info = reader
        .next_frame(&mut raw)
        .map_err(|e| AppError::PngDecode {
            path: path.to_path_buf(),
            message: e.to_string(),
        })?;
    let bytes = &raw[..info.buffer_size()];
    let pixel_count = (info.width as usize) * (info.height as usize);

    let rgb24 = match info.color_type {
        ColorType::Rgb => bytes.to_vec(),
        ColorType::Rgba => {
            let mut out = Vec::with_capacity(pixel_count * 3);
            for px in bytes.as_chunks::<4>().0 {
                out.push(px[0]);
                out.push(px[1]);
                out.push(px[2]);
            }
            out
        }
        ColorType::Grayscale => {
            let mut out = Vec::with_capacity(pixel_count * 3);
            for &g in bytes {
                out.push(g);
                out.push(g);
                out.push(g);
            }
            out
        }
        ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity(pixel_count * 3);
            for px in bytes.as_chunks::<2>().0 {
                out.push(px[0]);
                out.push(px[0]);
                out.push(px[0]);
            }
            out
        }
        other => {
            return Err(AppError::PngDecode {
                path: path.to_path_buf(),
                message: format!("Unsupported decoded PNG color type: {other:?}"),
            });
        }
    };

    Ok(DecodedImage {
        width: info.width,
        height: info.height,
        rgb24,
    })
}

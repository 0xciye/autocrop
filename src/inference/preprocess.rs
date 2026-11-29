use half::f16;

use crate::config::ColorChannelOrder;

#[derive(Debug, Clone, Copy)]
pub struct LetterboxMeta {
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
    pub src_width: u32,
    pub src_height: u32,
    pub dst_width: u32,
    pub dst_height: u32,
}

impl LetterboxMeta {
    pub fn compute(src_width: u32, src_height: u32, dst_width: u32, dst_height: u32) -> Self {
        let sw = src_width.max(1) as f32;
        let sh = src_height.max(1) as f32;
        let dw = dst_width.max(1) as f32;
        let dh = dst_height.max(1) as f32;
        let scale = (dw / sw).min(dh / sh);
        let new_w = (sw * scale).round();
        let new_h = (sh * scale).round();
        let pad_x = ((dw - new_w) * 0.5).floor();
        let pad_y = ((dh - new_h) * 0.5).floor();
        Self {
            scale,
            pad_x,
            pad_y,
            src_width,
            src_height,
            dst_width,
            dst_height,
        }
    }
}

const LETTERBOX_PAD_VAL: f32 = 114.0 / 255.0;

/// Letterboxes an RGB24 image directly into a pre-allocated NCHW f32 slice (`3 * dst_h * dst_w`).
/// Avoids intermediate resized image allocations on the hot path.
pub fn preprocess_rgb24_nchw_f32(
    src_rgb: &[u8],
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    color_order: ColorChannelOrder,
    dst_nchw: &mut [f32],
) -> LetterboxMeta {
    let meta = LetterboxMeta::compute(src_width, src_height, dst_width, dst_height);
    let dw = dst_width as usize;
    let dh = dst_height as usize;
    let plane = dw * dh;
    debug_assert!(dst_nchw.len() >= plane * 3);

    if src_width == dst_width && src_height == dst_height {
        let (r_plane, rest) = dst_nchw[..plane * 3].split_at_mut(plane);
        let (g_plane, b_plane) = rest.split_at_mut(plane);
        let scale = 1.0_f32 / 255.0_f32;
        match color_order {
            ColorChannelOrder::Rgb => {
                for (i, px) in src_rgb.as_chunks::<3>().0.iter().take(plane).enumerate() {
                    r_plane[i] = px[0] as f32 * scale;
                    g_plane[i] = px[1] as f32 * scale;
                    b_plane[i] = px[2] as f32 * scale;
                }
            }
            ColorChannelOrder::Bgr => {
                for (i, px) in src_rgb.as_chunks::<3>().0.iter().take(plane).enumerate() {
                    r_plane[i] = px[2] as f32 * scale;
                    g_plane[i] = px[1] as f32 * scale;
                    b_plane[i] = px[0] as f32 * scale;
                }
            }
        }
        return meta;
    }

    dst_nchw[..plane * 3].fill(LETTERBOX_PAD_VAL);

    let new_w = ((src_width as f32) * meta.scale).round().max(1.0) as usize;
    let new_h = ((src_height as f32) * meta.scale).round().max(1.0) as usize;
    let pad_x = (meta.pad_x as usize).min(dw.saturating_sub(new_w));
    let pad_y = (meta.pad_y as usize).min(dh.saturating_sub(new_h));

    let sw = src_width as usize;
    let sh = src_height as usize;
    let inv_255 = 1.0_f32 / 255.0_f32;
    let (c0_plane, rest) = dst_nchw[..plane * 3].split_at_mut(plane);
    let (c1_plane, c2_plane) = rest.split_at_mut(plane);

    for dy in 0..new_h {
        let sy_f = ((dy as f32 + 0.5) / meta.scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = sy_f.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = sy_f - y0 as f32;
        let row0 = y0 * sw * 3;
        let row1 = y1 * sw * 3;
        let dst_row_offset = (pad_y + dy) * dw + pad_x;

        for dx in 0..new_w {
            let sx_f = ((dx as f32 + 0.5) / meta.scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = sx_f.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = sx_f - x0 as f32;

            let i00 = row0 + x0 * 3;
            let i10 = row0 + x1 * 3;
            let i01 = row1 + x0 * 3;
            let i11 = row1 + x1 * 3;

            let w00 = (1.0 - wx) * (1.0 - wy);
            let w10 = wx * (1.0 - wy);
            let w01 = (1.0 - wx) * wy;
            let w11 = wx * wy;

            let r = (src_rgb[i00] as f32 * w00
                + src_rgb[i10] as f32 * w10
                + src_rgb[i01] as f32 * w01
                + src_rgb[i11] as f32 * w11)
                * inv_255;
            let g = (src_rgb[i00 + 1] as f32 * w00
                + src_rgb[i10 + 1] as f32 * w10
                + src_rgb[i01 + 1] as f32 * w01
                + src_rgb[i11 + 1] as f32 * w11)
                * inv_255;
            let b = (src_rgb[i00 + 2] as f32 * w00
                + src_rgb[i10 + 2] as f32 * w10
                + src_rgb[i01 + 2] as f32 * w01
                + src_rgb[i11 + 2] as f32 * w11)
                * inv_255;

            let out_idx = dst_row_offset + dx;
            match color_order {
                ColorChannelOrder::Rgb => {
                    c0_plane[out_idx] = r;
                    c1_plane[out_idx] = g;
                    c2_plane[out_idx] = b;
                }
                ColorChannelOrder::Bgr => {
                    c0_plane[out_idx] = b;
                    c1_plane[out_idx] = g;
                    c2_plane[out_idx] = r;
                }
            }
        }
    }

    meta
}

pub fn f32_slice_to_f16(src: &[f32], dst: &mut Vec<f16>) {
    dst.clear();
    dst.reserve(src.len());
    for &v in src {
        dst.push(f16::from_f32(v));
    }
}

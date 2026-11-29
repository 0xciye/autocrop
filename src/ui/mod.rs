pub mod file_dialog;

use slint::{Image, Rgb8Pixel, SharedPixelBuffer};

use crate::inference::postprocess::Detection;

slint::include_modules!();

/// Converts a captured RGB24 crop buffer into a Slint Image, drawing crisp detection boxes
/// directly onto a copy when real-time AI filter detections are present.
pub fn build_preview_image(
    rgb24: &[u8],
    width: u32,
    height: u32,
    detections: &[Detection],
) -> Image {
    let expected = (width as usize) * (height as usize) * 3;
    if width == 0 || height == 0 || rgb24.len() < expected {
        return Image::default();
    }

    let mut buf = SharedPixelBuffer::<Rgb8Pixel>::new(width, height);
    let dst = buf.make_mut_bytes();
    dst.copy_from_slice(&rgb24[..expected]);

    for det in detections {
        draw_rect_outline(
            dst,
            width as usize,
            height as usize,
            det.x1,
            det.y1,
            det.x2,
            det.y2,
            [34, 197, 94],
            2,
        );
    }

    Image::from_rgb8(buf)
}

#[allow(clippy::too_many_arguments)]
fn draw_rect_outline(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    color: [u8; 3],
    thickness: usize,
) {
    if width == 0 || height == 0 {
        return;
    }
    let lx = (x1.round() as isize).clamp(0, (width - 1) as isize) as usize;
    let ty = (y1.round() as isize).clamp(0, (height - 1) as isize) as usize;
    let rx = (x2.round() as isize).clamp(0, (width - 1) as isize) as usize;
    let by = (y2.round() as isize).clamp(0, (height - 1) as isize) as usize;
    if rx <= lx || by <= ty {
        return;
    }

    let mut set_px = |x: usize, y: usize| {
        if x < width && y < height {
            let idx = (y * width + x) * 3;
            rgb[idx] = color[0];
            rgb[idx + 1] = color[1];
            rgb[idx + 2] = color[2];
        }
    };

    for t in 0..thickness {
        let top_y = (ty + t).min(height - 1);
        let bot_y = by.saturating_sub(t);
        for x in lx..=rx {
            set_px(x, top_y);
            set_px(x, bot_y);
        }
        let left_x = (lx + t).min(width - 1);
        let right_x = rx.saturating_sub(t);
        for y in ty..=by {
            set_px(left_x, y);
            set_px(right_x, y);
        }
    }
}

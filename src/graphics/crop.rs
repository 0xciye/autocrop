use windows::Win32::Graphics::Direct3D11::D3D11_BOX;

use crate::error::{AppError, Result};

pub const MIN_CROP_SIZE: u32 = 16;

pub const CROP_SIZE_PRESETS: [u32; 7] = [224, 320, 416, 512, 640, 768, 1024];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CenterCropRect {
    pub screen_width: u32,
    pub screen_height: u32,
    pub crop_size: u32,
    pub left: u32,
    pub top: u32,
    pub right: u32,
    pub bottom: u32,
}

impl CenterCropRect {
    pub fn compute(screen_width: u32, screen_height: u32, crop_size: u32) -> Result<Self> {
        let max_size = screen_width.min(screen_height);
        if crop_size < MIN_CROP_SIZE || crop_size > max_size {
            return Err(AppError::InvalidCropSize {
                crop_size,
                screen_width,
                screen_height,
                min_size: MIN_CROP_SIZE,
                max_size,
            });
        }

        let x = (screen_width - crop_size) / 2;
        let y = (screen_height - crop_size) / 2;
        Ok(Self {
            screen_width,
            screen_height,
            crop_size,
            left: x,
            top: y,
            right: x + crop_size,
            bottom: y + crop_size,
        })
    }

    pub fn to_d3d11_box(self) -> D3D11_BOX {
        D3D11_BOX {
            left: self.left,
            top: self.top,
            front: 0,
            right: self.right,
            bottom: self.bottom,
            back: 1,
        }
    }

    pub fn width(self) -> u32 {
        self.right - self.left
    }

    pub fn height(self) -> u32 {
        self.bottom - self.top
    }
}

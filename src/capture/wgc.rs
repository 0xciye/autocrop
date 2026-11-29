use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crossbeam_channel::{Sender, TrySendError};
use parking_lot::{Condvar, Mutex};
use windows::Foundation::TypedEventHandler;
use windows::Graphics::Capture::{
    Direct3D11CaptureFramePool, GraphicsCaptureItem, GraphicsCaptureSession,
};
use windows::Graphics::DirectX::DirectXPixelFormat;
use windows::Graphics::SizeInt32;
use windows::Win32::Graphics::Direct3D11::ID3D11Texture2D;
use windows::Win32::System::WinRT::Direct3D11::IDirect3DDxgiInterfaceAccess;
use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
use windows::Win32::System::WinRT::{RO_INIT_MULTITHREADED, RoInitialize};
use windows::core::{IInspectable, Interface};

use crate::capture::{CaptureFrame, CaptureOptions, CaptureStatusEvent};
use crate::error::{AppError, Result};
use crate::graphics::crop::CenterCropRect;
use crate::graphics::device::D3D11GpuContext;
use crate::graphics::texture::{FrameBufferPool, GpuCenterCropper};

pub fn run_wgc_capture_loop(
    options: CaptureOptions,
    frame_tx: Sender<CaptureFrame>,
    status_tx: Sender<CaptureStatusEvent>,
    pool: Arc<FrameBufferPool>,
    stop_flag: Arc<AtomicBool>,
) -> Result<()> {
    unsafe {
        let _ = RoInitialize(RO_INIT_MULTITHREADED);
    }

    let mut recovery_attempts = 0u32;
    const MAX_RECOVERY_ATTEMPTS: u32 = 3;

    while !stop_flag.load(Ordering::Acquire) {
        match run_single_wgc_session(&options, &frame_tx, &status_tx, &pool, &stop_flag) {
            Ok(()) => return Ok(()),
            Err(AppError::DeviceLost(msg)) if recovery_attempts < MAX_RECOVERY_ATTEMPTS => {
                recovery_attempts += 1;
                let _ = status_tx.try_send(CaptureStatusEvent::Warning(format!(
                    "Capture device lost ({msg}). Attempting recovery {recovery_attempts}/{MAX_RECOVERY_ATTEMPTS}..."
                )));
                std::thread::sleep(Duration::from_millis(350));
            }
            Err(err) => return Err(err),
        }
    }

    Ok(())
}

/// Wraps MTA/multithread-protected D3D11/WinRT COM handles for free-threaded WGC callbacks.
struct SendCom<T>(T);

impl<T> SendCom<T> {
    fn get(&self) -> &T {
        &self.0
    }
}

unsafe impl<T> Send for SendCom<T> {}
unsafe impl<T> Sync for SendCom<T> {}

fn run_single_wgc_session(
    options: &CaptureOptions,
    frame_tx: &Sender<CaptureFrame>,
    status_tx: &Sender<CaptureStatusEvent>,
    pool: &Arc<FrameBufferPool>,
    stop_flag: &Arc<AtomicBool>,
) -> Result<()> {
    let gpu = D3D11GpuContext::new(options.preferred_gpu_index)?;
    let winrt_device = gpu.create_winrt_device()?;

    let item: GraphicsCaptureItem = unsafe {
        let interop = windows::core::factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>()?;
        interop.CreateForMonitor(options.monitor.hmonitor())?
    };

    let initial_size = item.Size()?;
    CenterCropRect::compute(
        initial_size.Width.max(0) as u32,
        initial_size.Height.max(0) as u32,
        options.crop_size,
    )?;

    let pixel_format = DirectXPixelFormat::B8G8R8A8UIntNormalized;
    let frame_pool = Direct3D11CaptureFramePool::CreateFreeThreaded(
        &winrt_device,
        pixel_format,
        2,
        initial_size,
    )?;

    let session = frame_pool.CreateCaptureSession(&item)?;
    let _ = session.SetIsCursorCaptureEnabled(options.include_cursor);
    let _ = session.SetIsBorderRequired(false);

    let cropper = Arc::new(Mutex::new(SendCom(GpuCenterCropper::new(
        gpu.device.clone(),
        gpu.context.clone(),
        options.crop_size,
    )?)));

    let wake_pair = Arc::new((Mutex::new(SessionSignal::Running), Condvar::new()));
    let last_size = Arc::new(Mutex::new(initial_size));
    let last_emit = Arc::new(Mutex::new(None::<Instant>));
    let min_interval = Duration::from_secs_f64(1.0 / options.target_fps.max(0.1));

    let closed_wake = Arc::clone(&wake_pair);
    let closed_token = item.Closed(
        &TypedEventHandler::<GraphicsCaptureItem, IInspectable>::new(move |_, _| {
            let (lock, cvar) = &*closed_wake;
            let mut sig = lock.lock();
            if matches!(*sig, SessionSignal::Running) {
                *sig = SessionSignal::Closed("Target monitor capture session closed".to_string());
                cvar.notify_all();
            }
            Ok(())
        }),
    )?;

    let cb_stop = Arc::clone(stop_flag);
    let cb_cropper = Arc::clone(&cropper);
    let cb_pool = Arc::clone(pool);
    let cb_tx = frame_tx.clone();
    let cb_status = status_tx.clone();
    let cb_last_size = Arc::clone(&last_size);
    let cb_last_emit = Arc::clone(&last_emit);
    let cb_wake = Arc::clone(&wake_pair);
    let cb_device = SendCom(winrt_device.clone());
    let crop_size = options.crop_size;

    let frame_token = frame_pool.FrameArrived(&TypedEventHandler::<
        Direct3D11CaptureFramePool,
        IInspectable,
    >::new(move |sender, _| {
        if cb_stop.load(Ordering::Acquire) {
            return Ok(());
        }
        let Some(fp) = sender.as_ref() else {
            return Ok(());
        };
        let capture_start = Instant::now();
        let Ok(frame) = fp.TryGetNextFrame() else {
            return Ok(());
        };

        let content_size = match frame.ContentSize() {
            Ok(s) => s,
            Err(_) => {
                let _ = frame.Close();
                return Ok(());
            }
        };

        {
            let mut prev = cb_last_size.lock();
            if content_size.Width != prev.Width || content_size.Height != prev.Height {
                if CenterCropRect::compute(
                    content_size.Width.max(0) as u32,
                    content_size.Height.max(0) as u32,
                    crop_size,
                )
                .is_err()
                {
                    let _ = frame.Close();
                    let (lock, cvar) = &*cb_wake;
                    *lock.lock() = SessionSignal::Fatal(format!(
                        "Monitor resolution changed to {}x{}, smaller than crop size {crop_size}px",
                        content_size.Width, content_size.Height
                    ));
                    cvar.notify_all();
                    return Ok(());
                }
                if fp
                    .Recreate(cb_device.get(), pixel_format, 2, content_size)
                    .is_ok()
                {
                    *prev = content_size;
                    let _ = cb_status.try_send(CaptureStatusEvent::ResolutionChanged {
                        width: content_size.Width as u32,
                        height: content_size.Height as u32,
                    });
                }
            }
        }

        // Rate-limit without busy-waiting or synthesizing duplicate frames.
        {
            let mut last = cb_last_emit.lock();
            if let Some(prev_t) = *last
                && capture_start.duration_since(prev_t) < min_interval
            {
                let _ = frame.Close();
                return Ok(());
            }
            *last = Some(capture_start);
        }

        let surface = match frame.Surface() {
            Ok(s) => s,
            Err(_) => {
                let _ = frame.Close();
                return Ok(());
            }
        };

        let d3d_texture: ID3D11Texture2D = match surface.cast::<IDirect3DDxgiInterfaceAccess>() {
            Ok(access) => match unsafe { access.GetInterface::<ID3D11Texture2D>() } {
                Ok(tex) => tex,
                Err(_) => {
                    let _ = frame.Close();
                    return Ok(());
                }
            },
            Err(_) => {
                let _ = frame.Close();
                return Ok(());
            }
        };

        let capture_dur = capture_start.elapsed();
        let crop_start = Instant::now();
        let mut rgb_buf = cb_pool.acquire();
        let crop_res = cb_cropper
            .lock()
            .0
            .crop_to_rgb24(&d3d_texture, rgb_buf.as_mut_slice());
        let crop_dur = crop_start.elapsed();
        let _ = frame.Close();

        match crop_res {
            Ok(_rect) => {
                let captured = CaptureFrame {
                    rgb24: rgb_buf,
                    width: crop_size,
                    height: crop_size,
                    captured_at: Instant::now(),
                    capture_duration: capture_dur,
                    crop_duration: crop_dur,
                };
                if let Err(TrySendError::Full(_)) = cb_tx.try_send(captured) {
                    let _ = cb_status.try_send(CaptureStatusEvent::FrameDropped);
                }
            }
            Err(AppError::DeviceLost(msg)) => {
                let (lock, cvar) = &*cb_wake;
                *lock.lock() = SessionSignal::DeviceLost(msg);
                cvar.notify_all();
            }
            Err(err) => {
                let _ = cb_status.try_send(CaptureStatusEvent::Warning(err.to_string()));
            }
        }

        Ok(())
    }))?;

    session.StartCapture()?;
    let _ = status_tx.try_send(CaptureStatusEvent::BackendActive(format!(
        "Windows Graphics Capture ({})",
        gpu.adapter_name
    )));

    let result = wait_until_stopped(&wake_pair, stop_flag);

    let _ = frame_pool.RemoveFrameArrived(frame_token);
    let _ = item.RemoveClosed(closed_token);
    let _ = session.Close();
    let _ = frame_pool.Close();

    result
}

enum SessionSignal {
    Running,
    DeviceLost(String),
    Closed(String),
    Fatal(String),
}

fn wait_until_stopped(
    wake_pair: &Arc<(Mutex<SessionSignal>, Condvar)>,
    stop_flag: &Arc<AtomicBool>,
) -> Result<()> {
    let (lock, cvar) = &**wake_pair;
    let mut guard = lock.lock();
    loop {
        if stop_flag.load(Ordering::Acquire) {
            return Ok(());
        }
        match &*guard {
            SessionSignal::Running => {
                cvar.wait_for(&mut guard, Duration::from_millis(50));
            }
            SessionSignal::DeviceLost(msg) => return Err(AppError::DeviceLost(msg.clone())),
            SessionSignal::Closed(msg) => return Err(AppError::Capture(msg.clone())),
            SessionSignal::Fatal(msg) => return Err(AppError::Capture(msg.clone())),
        }
    }
}

pub fn probe_wgc_supported() -> bool {
    unsafe {
        let _ = RoInitialize(RO_INIT_MULTITHREADED);
    }
    GraphicsCaptureSession::IsSupported().unwrap_or(false)
}

#[allow(dead_code)]
fn _size_eq(a: SizeInt32, b: SizeInt32) -> bool {
    a.Width == b.Width && a.Height == b.Height
}

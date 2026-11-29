use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::thread::{self, JoinHandle};

use windows::Win32::Foundation::{LPARAM, WPARAM};
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    HOT_KEY_MODIFIERS, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, MOD_WIN, RegisterHotKey,
    UnregisterHotKey, VK_F1,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetMessageW, MSG, PostThreadMessageW, WM_HOTKEY, WM_QUIT,
};

use crate::error::{AppError, Result};

pub const HOTKEY_ID_CAPTURE: i32 = 0x4143;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedHotkey {
    pub modifiers: u32,
    pub vk: u32,
}

pub fn parse_hotkey(spec: &str) -> Result<Option<ParsedHotkey>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
        return Ok(None);
    }

    let mut modifiers = MOD_NOREPEAT.0;
    let mut vk: Option<u32> = None;

    for raw in trimmed.split('+') {
        let token = raw.trim().to_ascii_uppercase();
        match token.as_str() {
            "CTRL" | "CONTROL" => modifiers |= MOD_CONTROL.0,
            "SHIFT" => modifiers |= MOD_SHIFT.0,
            "ALT" => modifiers |= MOD_ALT.0,
            "WIN" | "SUPER" => modifiers |= MOD_WIN.0,
            key => {
                let code = parse_virtual_key(key).ok_or_else(|| {
                    AppError::Hotkey(format!("Unsupported hotkey key token: '{key}'"))
                })?;
                if vk.is_some() {
                    return Err(AppError::Hotkey(format!(
                        "Hotkey '{spec}' specifies more than one primary key"
                    )));
                }
                vk = Some(code);
            }
        }
    }

    let vk = vk.ok_or_else(|| {
        AppError::Hotkey(format!(
            "Hotkey '{spec}' is missing a primary key (e.g. F9)"
        ))
    })?;
    Ok(Some(ParsedHotkey { modifiers, vk }))
}

fn parse_virtual_key(key: &str) -> Option<u32> {
    if key.len() == 1 {
        let b = key.as_bytes()[0];
        if b.is_ascii_uppercase() || b.is_ascii_digit() {
            return Some(b as u32);
        }
    }
    if let Some(num) = key.strip_prefix('F')
        && let Ok(n) = num.parse::<u32>()
        && (1..=24).contains(&n)
    {
        return Some(VK_F1.0 as u32 + (n - 1));
    }
    if let Some(num) = key.strip_prefix("NUMPAD")
        && let Ok(n) = num.parse::<u32>()
        && n <= 9
    {
        return Some(0x60 + n);
    }
    match key {
        "SPACE" => Some(0x20),
        "PGUP" | "PAGEUP" => Some(0x21),
        "PGDN" | "PAGEDOWN" => Some(0x22),
        "END" => Some(0x23),
        "HOME" => Some(0x24),
        "INSERT" | "INS" => Some(0x2D),
        "DELETE" | "DEL" => Some(0x2E),
        "PAUSE" => Some(0x13),
        "TILDE" | "GRAVE" | "`" | "~" => Some(0xC0),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub struct HotkeyBindReport {
    pub status: String,
    pub ok: bool,
}

pub struct GlobalHotkeyListener {
    thread_id: Arc<AtomicU32>,
    stop_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl GlobalHotkeyListener {
    pub fn start<F>(capture_spec: &str, on_trigger: F) -> Result<(Option<Self>, HotkeyBindReport)>
    where
        F: Fn() + Send + 'static,
    {
        let parsed = match parse_hotkey(capture_spec) {
            Ok(Some(p)) => p,
            Ok(None) => {
                return Ok((
                    None,
                    HotkeyBindReport {
                        status: "Disabled".to_string(),
                        ok: true,
                    },
                ));
            }
            Err(err) => {
                return Ok((
                    None,
                    HotkeyBindReport {
                        status: format!("Invalid: {err}"),
                        ok: false,
                    },
                ));
            }
        };

        let label = capture_spec.trim().to_string();
        let thread_id = Arc::new(AtomicU32::new(0));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let (init_tx, init_rx) = crossbeam_channel::bounded::<HotkeyBindReport>(1);

        let tid_clone = Arc::clone(&thread_id);
        let stop_clone = Arc::clone(&stop_flag);

        let handle = thread::Builder::new()
            .name("autocrop-hotkey".to_string())
            .spawn(move || unsafe {
                let tid = GetCurrentThreadId();
                tid_clone.store(tid, Ordering::Release);

                match RegisterHotKey(
                    None,
                    HOTKEY_ID_CAPTURE,
                    HOT_KEY_MODIFIERS(parsed.modifiers),
                    parsed.vk,
                ) {
                    Ok(()) => {
                        let _ = init_tx.send(HotkeyBindReport {
                            status: format!("Active ({label})"),
                            ok: true,
                        });
                    }
                    Err(e) => {
                        let _ = init_tx.send(HotkeyBindReport {
                            status: format!(
                                "Conflict: '{label}' is already used by another app ({e})"
                            ),
                            ok: false,
                        });
                        return;
                    }
                }

                let mut msg = MSG::default();
                while !stop_clone.load(Ordering::Acquire) {
                    let ret = GetMessageW(&mut msg, None, 0, 0);
                    if ret.0 <= 0 {
                        break;
                    }
                    if msg.message == WM_HOTKEY && msg.wParam.0 == HOTKEY_ID_CAPTURE as usize {
                        on_trigger();
                    }
                }

                let _ = UnregisterHotKey(None, HOTKEY_ID_CAPTURE);
            })
            .map_err(|e| AppError::Hotkey(format!("Failed to spawn hotkey thread: {e}")))?;

        let report = init_rx
            .recv()
            .map_err(|_| AppError::Hotkey("Hotkey thread exited during startup".to_string()))?;

        if !report.ok {
            let _ = handle.join();
            return Ok((None, report));
        }

        Ok((
            Some(Self {
                thread_id,
                stop_flag,
                handle: Some(handle),
            }),
            report,
        ))
    }

    pub fn thread_id(&self) -> u32 {
        self.thread_id.load(Ordering::Acquire)
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        let tid = self.thread_id.load(Ordering::Acquire);
        if tid != 0 {
            unsafe {
                let _ = PostThreadMessageW(tid, WM_QUIT, WPARAM(0), LPARAM(0));
            }
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for GlobalHotkeyListener {
    fn drop(&mut self) {
        self.stop();
    }
}

# AutoCrop Design System

## Design Read

Reading this as: Native Windows 11 desktop screen capture and AI dataset curation instrument for ML engineers and dataset collectors, in a restrained tactile instrument-panel style aligned with Windows 11 Fluent surfaces, dial ENERGY 1 / RHYTHM 2 / MOTION 1.

Surface Mode (impeccable): **Operate**. Familiarity, scanability, state clarity, and high information density take priority over decorative expression.

## Dials

- **ENERGY 1 (Calm):** Dataset collection runs alongside active workloads; a calm surface stays legible during long capture sessions.
- **RHYTHM 2 (Consistent with deliberate focal breaks):** Each page leads with one primary operational focal point (Capture: live viewfinder + armed toggle; AI Filter: model diagnostics + validation rules; Dataset: active progress + destructive confirmation gate; Settings: grouped preference rows) instead of uniform card grids.
- **MOTION 1 (Hover and state transitions only):** Transitions stay at 120-160ms for control feedback and live state changes, with zero decorative loops or pulsing indicators.

## Visual Identity & Motif

- **Identity Motif:** Square center-crop viewfinder corner reticle (`Crop Size x Crop Size`). Used in the application header mark and as the live crop framing overlay to connect chrome directly to physical pixel framing.
- **Elevation:** Single declaration via crisp 1px surface hairlines rather than stacked drop shadows. No blur/glassmorphism, no glow halos, no gradients, no nested cards.

## Color System (Dark & Light)

Both themes are first-class and meet WCAG AA contrast (>= 4.5:1 normal text, >= 3:1 large text and UI controls).

| Role | Dark Theme | Light Theme | Reason (R-31) |
|---|---|---|---|
| Canvas (App Ground) | `#121417` | `#F4F5F7` | Neutral slate base reduces eye fatigue in dim rooms (dark) and office lighting (light). |
| Navigation Rail | `#171A1F` | `#EBEEF2` | Slightly cooler/deeper neutral layer separates persistent navigation from active work. |
| Elevated Panel | `#1C2026` | `#FFFFFF` | Clean container separation using 1px border hairlines instead of heavy drop shadows. |
| Control Surface | `#252A33` | `#F0F2F6` | Tactile interactive affordance for inputs, presets, and secondary actions. |
| Hairline Border | `#2E3440` | `#D5DAE2` | Crisp structural boundaries without visual clutter. |
| Primary Text | `#F0F3F8` | `#11161D` | High readability (> 13:1 contrast) for primary labels and values. |
| Secondary Text | `#A3AEBE` | `#4A5568` | Clear secondary hierarchy maintaining > 6:1 contrast on both surfaces. |
| Primary Accent | `#4C9AFF` | `#1D5BB8` | Single cobalt-steel accent reserved strictly for primary actions, active nav, and focus rings. |
| Semantic Active (Capture) | `#22C55E` | `#15803D` | Unmistakable recording/valid state indicator only when live. |
| Semantic Warning | `#F59E0B` | `#B45309` | Disk protection warnings and dry-run previews. |
| Semantic Danger / Error | `#EF4444` | `#B91C1C` | Destructive deletion confirmation and processing errors. |

## Typography

- **UI Face:** `Segoe UI Variable` (fallback `Segoe UI`). Native Windows 11 workhorse sans for instant platform familiarity and crisp ClearType rendering at all DPI scales.
- **Data / Telemetry Face:** `Cascadia Mono` (fallback `Consolas`). Used strictly for tabular numeric telemetry (FPS, latency ms, pixel coordinates, RAM/VRAM, file paths) so live numbers never jitter horizontally.
- **Scale:** Page Title `20px` SemiBold, Section Heading `14px` SemiBold, Body / Control `13px` Regular, Caption / Unit `11px` Medium.

## Radii & Spacing

- **Border Radius:** Panels `6px`, Buttons & Inputs `4px`, Presets & Compact Pills `4px`, Toggle Switch `10px`. Consistent functional radius hierarchy without uniform pill-shapes.
- **Spacing Scale:** `4px` micro, `8px` intra-group, `12px` control row gap, `16px` panel padding, `20px` section break (more space above headings than below).

## Interaction & Accessibility

- Keyboard operable (`Tab`, `Shift+Tab`, `Enter`, `Space`, `Escape` for modal dialogs) with visible 2px focus ring in Primary Accent.
- Explicit empty, loading, active, and error states on every operational panel naming the cause and next action.
- Zero em dashes, zero decorative emojis, zero fabricated numbers (`N/A` when unmeasurable).

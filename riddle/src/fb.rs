//! Geometry helpers. Drawing lives in surface.rs.

use std::sync::OnceLock;

/// Canvas dimensions, fixed once by the display backend at startup (the qtfb
/// format's buffer size, or the panel size in takeover mode). A memoized
/// global rather than compile-time constants so one binary serves every
/// device (Ferrari, Chiappa, Tatsu, ...).
static CANVAS: OnceLock<(usize, usize)> = OnceLock::new();

/// Record the canvas size. Called exactly once, from `Display::open`.
pub fn set_canvas(w: usize, h: usize) {
    let _ = CANVAS.set((w, h));
}

/// Canvas width in pixels. Defaults to the Paper Pro's 1620x2160 if queried
/// before the display is open (only the oracle-test path does that).
pub fn screen_w() -> usize {
    CANVAS.get().map_or(1620, |c| c.0)
}

/// Canvas height in pixels.
pub fn screen_h() -> usize {
    CANVAS.get().map_or(2160, |c| c.1)
}

/// Grow-only pixel bounding box, used to build update/dissolve regions.
#[derive(Clone, Copy, Debug)]
pub struct BBox {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
}

impl BBox {
    pub fn empty() -> Self {
        Self { x0: i32::MAX, y0: i32::MAX, x1: i32::MIN, y1: i32::MIN }
    }
    pub fn is_empty(&self) -> bool {
        self.x0 > self.x1
    }
    pub fn add(&mut self, x: i32, y: i32, margin: i32) {
        self.x0 = self.x0.min(x - margin).max(0);
        self.y0 = self.y0.min(y - margin).max(0);
        self.x1 = self.x1.max(x + margin).min(screen_w() as i32 - 1);
        self.y1 = self.y1.max(y + margin).min(screen_h() as i32 - 1);
    }
    pub fn rect(&self) -> (i32, i32, i32, i32) {
        (self.x0, self.y0, self.x1 - self.x0 + 1, self.y1 - self.y0 + 1)
    }
}

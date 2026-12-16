//! The screen: a 320x240 ILI9342C on SPI2, landscape. From the top: a status line, a
//! waterfall of 400-1200 Hz (the model's input band), the decoded text, a footer.

use embedded_graphics::mono_font::ascii::{FONT_10X20, FONT_6X10};
use embedded_graphics::mono_font::MonoTextStyle;
use embedded_graphics::pixelcolor::Rgb565;
use embedded_graphics::prelude::*;
use embedded_graphics::primitives::{PrimitiveStyle, Rectangle};
use embedded_graphics::text::{Baseline, Text};
use esp_idf_svc::hal::delay::Ets;
use esp_idf_svc::hal::gpio::{InputPin, Output, OutputPin, PinDriver};
use esp_idf_svc::hal::spi::{config, SpiAnyPins, SpiDeviceDriver, SpiDriver, SpiDriverConfig};
use esp_idf_svc::hal::units::FromValueType;
use mipidsi::interface::SpiInterface;
use mipidsi::models::ILI9342CRgb565;
use mipidsi::options::{ColorInversion, ColorOrder};

use crate::board;

/// No MISO.
type NoPin = esp_idf_svc::hal::gpio::AnyIOPin<'static>;
#[allow(dead_code)]
fn _input_pin_bound<T: InputPin>() {}

pub const W: usize = 320;
pub const H: usize = 240;
const STATUS_H: usize = 14;
const WF_Y: usize = STATUS_H;
pub const WF_H: usize = 80;
/// The waterfall's band: 800 Hz from `wf_lo()` (bin k of a column is wf_lo + 12.5 k Hz),
/// 10 Hz a row, the highest at the top. It moves with the pitch as the detector's band does
/// (`band_lo`): 400-1200 Hz at 700 Hz.
const WF_SPAN: f64 = 800.0;
/// wf_lo in Hz, set by `set_band` (the screen task is its only user)
static WF_LO_HZ: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(400);

fn wf_lo() -> f64 {
    WF_LO_HZ.load(core::sync::atomic::Ordering::Relaxed) as f64
}

/// The waterfall's lowest frequency for a CW pitch: 300 Hz below it, on a 12.5 Hz bin (the
/// band must end below 1600 Hz, the 3200 Hz input's limit).
pub fn band_lo(pitch: f64) -> f64 {
    (((pitch - 300.0) / 12.5).floor() * 12.5).clamp(0.0, 787.5)
}

/// Show `lo..lo + 800` Hz from now on (the columns must come from the same bins).
pub fn set_band(lo: f64) {
    WF_LO_HZ.store(lo as u32, core::sync::atomic::Ordering::Relaxed);
}

/// The waterfall row of a frequency (may lie off the waterfall).
fn row_of(f: f64) -> i32 {
    ((wf_lo() + WF_SPAN - f) / WF_SPAN * WF_H as f64 - 0.5).round() as i32
}

/// The column bin shown on a waterfall row.
fn bin_of(y: usize) -> usize {
    let f = wf_lo() + WF_SPAN - (y as f64 + 0.5) * WF_SPAN / WF_H as f64;
    (((f - wf_lo()) / 12.5).round() as usize).min(64)
}
/// The strip right of the waterfall where the stations heard lately are marked, px.
const MARK_W: usize = 12;
/// The waterfall's width.
const WF_W: usize = W - MARK_W;
const TEXT_Y: usize = WF_Y + WF_H + 4;
const TEXT_ROWS: usize = 5;
/// the other callers' line, below the text
const SIDE_Y: usize = TEXT_Y + TEXT_ROWS * 20 + 2;
const TEXT_COLS: usize = W / 10;
const FOOT_Y: usize = H - 12;

/// Characters below this confidence are drawn in amber, to stand out: a doubtful character is
/// the one the operator should check by ear (a faint one could not be read at all).
const FAINT_BELOW: f32 = 0.6;
/// Wait for each SPI transfer in a busy loop (no queued DMA transactions).
const SPI_POLLING: bool = true;

type Spi = SpiDeviceDriver<'static, SpiDriver<'static>>;
type Dc = PinDriver<'static, Output>;
type Lcd = mipidsi::Display<SpiInterface<'static, Spi, Dc>, ILI9342CRgb565, mipidsi::NoResetPin>;

pub struct Screen {
    lcd: Lcd,
    /// the waterfall's next column
    wf_x: usize,
    palette: [Rgb565; 64],
    /// the text area as shown: (char, faint) per cell
    shown: Vec<(u8, bool)>,
}

/// An off-screen image: text is drawn here pixel by pixel, then sent in one transfer
/// (drawing straight to the panel costs one SPI transaction a pixel).
struct Canvas {
    w: usize,
    h: usize,
    px: Vec<Rgb565>,
}

impl Canvas {
    fn new(w: usize, h: usize, bg: Rgb565) -> Self {
        Self { w, h, px: vec![bg; w * h] }
    }

    fn blit(&self, lcd: &mut Lcd, x: usize, y: usize) {
        let r = Rectangle::new(Point::new(x as i32, y as i32), Size::new(self.w as u32, self.h as u32));
        lcd.fill_contiguous(&r, self.px.iter().copied()).ok();
    }
}

impl OriginDimensions for Canvas {
    fn size(&self) -> Size {
        Size::new(self.w as u32, self.h as u32)
    }
}

impl DrawTarget for Canvas {
    type Color = Rgb565;
    type Error = core::convert::Infallible;

    fn draw_iter<I: IntoIterator<Item = Pixel<Rgb565>>>(&mut self, pixels: I) -> Result<(), Self::Error> {
        for Pixel(p, c) in pixels {
            if p.x >= 0 && p.y >= 0 && (p.x as usize) < self.w && (p.y as usize) < self.h {
                self.px[p.y as usize * self.w + p.x as usize] = c;
            }
        }
        Ok(())
    }
}

/// A colour for a level in 0..=1: black, blue, cyan, yellow, white.
fn heat(v: f32) -> Rgb565 {
    let v = v.clamp(0.0, 1.0);
    let stops: [(f32, (u8, u8, u8)); 5] = [(0.0, (0, 0, 0)), (0.3, (0, 0, 160)), (0.55, (0, 180, 220)), (0.8, (250, 230, 0)), (1.0, (255, 255, 255))];
    for w in stops.windows(2) {
        let ((a, ca), (b, cb)) = (w[0], w[1]);
        if v <= b {
            let t = (v - a) / (b - a);
            let m = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t) as u8;
            return Rgb565::new(m(ca.0, cb.0) >> 3, m(ca.1, cb.1) >> 2, m(ca.2, cb.2) >> 3);
        }
    }
    Rgb565::WHITE
}

impl Screen {
    pub fn new(
        spi: impl SpiAnyPins + 'static,
        sck: impl OutputPin + 'static,
        mosi: impl OutputPin + 'static,
        cs: impl OutputPin + 'static,
        dc: impl OutputPin + 'static,
    ) -> anyhow::Result<Self> {
        let driver = SpiDriver::new(spi, sck, mosi, None::<NoPin>, &SpiDriverConfig::new().dma(esp_idf_svc::hal::spi::Dma::Auto(4096)))?;
        let cfg = config::Config::new().baudrate(20.MHz().into()).polling(SPI_POLLING);
        let spi = SpiDeviceDriver::new(driver, Some(cs), &cfg)?;
        let dc = PinDriver::output(dc)?;
        let buf: &'static mut [u8] = Box::leak(vec![0u8; 4096].into_boxed_slice());
        let di = SpiInterface::new(spi, dc, buf);
        let lcd = mipidsi::Builder::new(ILI9342CRgb565, di)
            .display_size(W as u16, H as u16)
            .invert_colors(ColorInversion::Inverted)
            .color_order(ColorOrder::Bgr)
            .init(&mut Ets)
            .map_err(|e| anyhow::anyhow!("screen init: {e:?}"))?;
        let mut s = Self { lcd, wf_x: 0, palette: core::array::from_fn(|i| heat(i as f32 / 63.0)), shown: vec![(b' ', false); TEXT_COLS * TEXT_ROWS] };
        // a test pattern for a moment (red, green, blue bands), then black
        for (i, c) in [Rgb565::RED, Rgb565::GREEN, Rgb565::BLUE].iter().enumerate() {
            let r = Rectangle::new(Point::new(0, (i * 80) as i32), Size::new(W as u32, 80));
            r.into_styled(PrimitiveStyle::with_fill(*c)).draw(&mut s.lcd).ok();
        }
        esp_idf_svc::hal::delay::FreeRtos::delay_ms(1500);
        Rectangle::new(Point::new(0, 0), Size::new(W as u32, H as u32)).into_styled(PrimitiveStyle::with_fill(Rgb565::BLACK)).draw(&mut s.lcd).ok();
        log::info!("[screen] ILI9342C up, {W}x{H}");
        Ok(s)
    }

    /// The status line at the top.
    pub fn status(&mut self, text: &str) {
        let mut c = Canvas::new(W, STATUS_H, Rgb565::new(2, 6, 4));
        Text::with_baseline(text, Point::new(3, 2), MonoTextStyle::new(&FONT_6X10, Rgb565::WHITE), Baseline::Top).draw(&mut c).ok();
        c.blit(&mut self.lcd, 0, 0);
    }

    /// The other callers' calls (`Single::side_jobs`), newest first, as many as fit.
    pub fn side(&mut self, calls: &[String]) {
        let mut c = Canvas::new(W, 20, Rgb565::BLACK);
        let mut line = String::new();
        for call in calls {
            if !line.is_empty() && line.len() + 1 + call.len() > TEXT_COLS - 2 {
                break;
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(call);
        }
        if !line.is_empty() {
            Text::with_baseline("+", Point::new(0, 0), MonoTextStyle::new(&FONT_10X20, Rgb565::new(10, 40, 31)), Baseline::Top).draw(&mut c).ok();
            Text::with_baseline(&line, Point::new(14, 0), MonoTextStyle::new(&FONT_10X20, Rgb565::new(10, 50, 31)), Baseline::Top).draw(&mut c).ok();
        }
        c.blit(&mut self.lcd, 0, SIDE_Y);
    }

    /// The footer.
    pub fn footer(&mut self, text: &str) {
        let mut c = Canvas::new(W, H - FOOT_Y, Rgb565::BLACK);
        Text::with_baseline(text, Point::new(3, 1), MonoTextStyle::new(&FONT_6X10, Rgb565::new(20, 40, 20)), Baseline::Top).draw(&mut c).ok();
        c.blit(&mut self.lcd, 0, FOOT_Y);
    }

    /// Add waterfall columns (65 bins each, already scaled to 0..1), oldest first. Time runs
    /// left to right and the trace sweeps across: each column is drawn at the cursor, so
    /// a signal shows as dashes; 400-1200 Hz is shown.
    /// `lock`: the locked station's frequency, marked in red; `cands`: the stations heard
    /// lately, marked in the strip on the right (the ones a touch can choose); `window`:
    /// (pitch, half width), where the operator tunes the wanted station in: the pitch a dotted
    /// cyan line, the window's edges sparser dots, and the window shaded in the strip.
    pub fn waterfall(&mut self, cols: &[[f32; 65]], lock: Option<f64>, cands: &[f64], window: Option<(f64, f64)>) {
        self.marks(lock, cands, window);
        let on = |f: f64| Some(row_of(f)).filter(|y| (0..WF_H as i32).contains(y)).map(|y| y as usize);
        let mark = lock.and_then(on);
        let pitch = window.and_then(|w| on(w.0));
        let edges = window.map_or([None, None], |w| [on(w.0 + w.1), on(w.0 - w.1)]);
        let bins: [usize; WF_H] = core::array::from_fn(bin_of);
        let mut i = 0;
        while i < cols.len() {
            // the columns up to the right edge, plus the cursor after them, in one transfer
            let x0 = self.wf_x;
            let n = (cols.len() - i).min(WF_W - x0);
            let wide = (n + 1).min(WF_W - x0);
            let mut img = vec![Rgb565::new(10, 20, 10); wide * WF_H];
            for (j, col) in cols[i..i + n].iter().enumerate() {
                for y in 0..WF_H {
                    img[y * wide + j] = self.palette[((col[bins[y]].clamp(0.0, 1.0)) * 63.0) as usize];
                }
                // dots fixed to the screen's columns, so they stand still as the trace sweeps
                let x = x0 + j;
                if let Some(y) = pitch.filter(|_| x % 3 == 0) {
                    img[y * wide + j] = Rgb565::CYAN;
                }
                for y in edges.iter().flatten().filter(|_| x % 6 == 0) {
                    img[y * wide + j] = Rgb565::new(0, 40, 20);
                }
                if let Some(y) = mark {
                    img[y * wide + j] = Rgb565::RED;
                }
            }
            let r = Rectangle::new(Point::new(x0 as i32, WF_Y as i32), Size::new(wide as u32, WF_H as u32));
            self.lcd.fill_contiguous(&r, img.iter().copied()).ok();
            self.wf_x = (x0 + n) % WF_W;
            i += n;
            if self.wf_x == 0 && wide == n {
                // wrapped: the cursor goes at the left edge
                let c = Rectangle::new(Point::new(0, WF_Y as i32), Size::new(1, WF_H as u32));
                self.lcd.fill_solid(&c, Rgb565::new(10, 20, 10)).ok();
            }
        }
    }

    /// The strip right of the waterfall: a triangle pointing at each station heard lately,
    /// yellow, the locked one red; one above or below the waterfall's range is drawn at its
    /// edge, half size.
    fn marks(&mut self, lock: Option<f64>, cands: &[f64], window: Option<(f64, f64)>) {
        let mut c = Canvas::new(MARK_W, WF_H, Rgb565::new(2, 6, 4));
        if let Some((p, hw)) = window {
            let (y0, y1) = (row_of(p + hw).max(0), row_of(p - hw).min(WF_H as i32 - 1));
            for y in y0..=y1 {
                let col = if y == row_of(p) { Rgb565::CYAN } else { Rgb565::new(4, 16, 12) };
                for x in 0..MARK_W {
                    c.px[y as usize * MARK_W + x] = col;
                }
            }
        }
        let y_of = row_of;
        let mut draw = |f: f64, col: Rgb565| {
            let y = y_of(f);
            let (yc, r) = if y < 0 { (0, 2) } else if y >= WF_H as i32 { (WF_H as i32 - 1, 2) } else { (y, 4) };
            for dy in -r..=r {
                let y = yc + dy;
                if !(0..WF_H as i32).contains(&y) {
                    continue;
                }
                // a triangle pointing left, its tip on the station's row
                let w0 = 1 + dy.unsigned_abs() as usize;
                for x in w0..MARK_W - 1 {
                    c.px[y as usize * MARK_W + x] = col;
                }
            }
        };
        for &f in cands {
            if !lock.is_some_and(|l| (l - f).abs() <= 20.0) {
                draw(f, Rgb565::YELLOW);
            }
        }
        if let Some(f) = lock {
            draw(f, Rgb565::RED);
        }
        c.blit(&mut self.lcd, WF_W, WF_Y);
    }

    /// Show the last characters: (ASCII, confidence), oldest first. Wraps at the screen width;
    /// only cells that changed are redrawn.
    pub fn text(&mut self, chars: &[(u8, f32)]) {
        // lay out: break lines at the width, preferring word gaps
        let mut lines: Vec<Vec<(u8, bool)>> = vec![Vec::new()];
        for &(c, p) in chars {
            if c == b'\n' {
                if !lines.last().unwrap().is_empty() {
                    lines.push(Vec::new());
                }
                continue;
            }
            let cur = lines.last_mut().unwrap();
            if cur.len() == TEXT_COLS {
                // move the unfinished word to the next line
                let cut = cur.iter().rposition(|x| x.0 == b' ').map(|i| i + 1).unwrap_or(TEXT_COLS);
                let tail: Vec<_> = cur.drain(cut..).collect();
                lines.push(tail);
            }
            let cur = lines.last_mut().unwrap();
            if !(cur.is_empty() && c == b' ') {
                cur.push((c, p < FAINT_BELOW));
            }
        }
        let start = lines.len().saturating_sub(TEXT_ROWS);
        let mut want = vec![(b' ', false); TEXT_COLS * TEXT_ROWS];
        for (r, line) in lines[start..].iter().enumerate() {
            for (c, &cell) in line.iter().enumerate().take(TEXT_COLS) {
                want[r * TEXT_COLS + c] = cell;
            }
        }
        self.cells(&want);
    }

    /// Draw the text area's cells that changed.
    fn cells(&mut self, want: &[(u8, bool)]) {
        let bright = MonoTextStyle::new(&FONT_10X20, Rgb565::WHITE);
        let faint = MonoTextStyle::new(&FONT_10X20, Rgb565::new(31, 36, 0));
        for (i, (&w, s)) in want.iter().zip(self.shown.iter_mut()).enumerate() {
            if w == *s {
                continue;
            }
            let (x, y) = ((i % TEXT_COLS) * 10, TEXT_Y + (i / TEXT_COLS) * 20);
            let mut cell = Canvas::new(10, 20, Rgb565::BLACK);
            if w.0 != b' ' {
                let mut b = [0u8; 4];
                let st = (w.0 as char).encode_utf8(&mut b);
                Text::with_baseline(st, Point::zero(), if w.1 { faint } else { bright }, Baseline::Top).draw(&mut cell).ok();
            }
            cell.blit(&mut self.lcd, x, y);
            *s = w;
        }
    }

    /// The text row at a height (rows of 20 px from the text area's top), if inside it.
    pub fn text_row(y: u16) -> Option<usize> {
        let y = y as usize;
        (TEXT_Y..TEXT_Y + TEXT_ROWS * 20).contains(&y).then(|| (y - TEXT_Y) / 20)
    }

    /// The top of a text row.
    pub fn row_y(row: usize) -> u16 {
        (TEXT_Y + row * 20) as u16
    }

    /// Lines of text in the text area, from its top (each at most 32 characters).
    pub fn lines(&mut self, lines: &[&str]) {
        let mut want = vec![(b' ', false); TEXT_COLS * TEXT_ROWS];
        for (r, l) in lines.iter().enumerate().take(TEXT_ROWS) {
            for (c, b) in l.bytes().enumerate().take(TEXT_COLS) {
                want[r * TEXT_COLS + c] = (b, false);
            }
        }
        self.cells(&want);
    }

    /// Clear the text area.
    pub fn clear_text(&mut self) {
        self.text(&[]);
    }
}

#[allow(dead_code)]
fn _pins_documented() -> (i32, i32, i32, i32) {
    (board::LCD_SCK, board::LCD_MOSI, board::LCD_CS, board::LCD_DC)
}

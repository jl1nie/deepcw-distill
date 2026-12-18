//! The touch panel: an FT6336 on the internal I2C bus (0x38), read by polling. Coordinates
//! are the panel's own landscape ones, the same as the screen's: x 0..320, y 0..240.

use std::time::{Duration, Instant};

use esp_idf_svc::hal::i2c::I2cDriver;

use crate::board;

pub struct Touch {
    down: bool,
    /// when the finger came down, and whether that press already counted as a long one
    since: Option<Instant>,
    long_done: bool,
}

/// What a press on the decoding screen meant (`Touch::gesture`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gesture {
    /// lifted before `LONG`
    Tap,
    /// held for `LONG` (reported while still held)
    Long,
}

/// A press held this long is a long press.
pub const LONG: Duration = Duration::from_millis(800);

impl Touch {
    pub fn new(i2c: &mut I2cDriver) -> anyhow::Result<Self> {
        // normal operating mode; report by polling (no interrupt pulses)
        board::write(i2c, board::FT6336, 0x00, 0x00)?;
        board::write(i2c, board::FT6336, 0xA4, 0x00)?;
        Ok(Self { down: false, since: None, long_done: false })
    }

    /// A new touch since the last call: where the finger came down (touch-down only; holding
    /// or sliding gives nothing more).
    pub fn tap(&mut self, i2c: &mut I2cDriver) -> Option<(u16, u16)> {
        let mut b = [0u8; 5];
        if i2c.write_read(board::FT6336, &[0x02], &mut b, 20).is_err() {
            return None;
        }
        let n = b[0] & 0x0F;
        if n == 0 || n > 2 {
            self.down = false;
            return None;
        }
        if self.down {
            return None;
        }
        self.down = true;
        let x = (((b[1] & 0x0F) as u16) << 8) | b[2] as u16;
        let y = (((b[3] & 0x0F) as u16) << 8) | b[4] as u16;
        Some((x, y))
    }

    /// A press anywhere, by how long it was held: a tap counts when the finger lifts (before
    /// `LONG`), a long press as soon as it has been held for `LONG`. Poll every 0.1 s or so.
    pub fn gesture(&mut self, i2c: &mut I2cDriver) -> Option<Gesture> {
        let mut b = [0u8; 1];
        if i2c.write_read(board::FT6336, &[0x02], &mut b, 20).is_err() {
            return None;
        }
        let n = b[0] & 0x0F;
        if n == 0 || n > 2 {
            self.down = false;
            let tap = self.since.take().is_some() && !core::mem::take(&mut self.long_done);
            return tap.then_some(Gesture::Tap);
        }
        if self.down && self.since.is_none() {
            return None; // still the press `tap` reported (a menu choice)
        }
        self.down = true;
        let since = *self.since.get_or_insert_with(Instant::now);
        if !self.long_done && since.elapsed() >= LONG {
            self.long_done = true;
            return Some(Gesture::Long);
        }
        None
    }
}

//! The touch panel: an FT6336 on the internal I2C bus (0x38), read by polling. Coordinates
//! are the panel's own landscape ones, the same as the screen's: x 0..320, y 0..240.

use esp_idf_svc::hal::i2c::I2cDriver;

use crate::board;

pub struct Touch {
    down: bool,
}

impl Touch {
    pub fn new(i2c: &mut I2cDriver) -> anyhow::Result<Self> {
        // normal operating mode; report by polling (no interrupt pulses)
        board::write(i2c, board::FT6336, 0x00, 0x00)?;
        board::write(i2c, board::FT6336, 0xA4, 0x00)?;
        Ok(Self { down: false })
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
}

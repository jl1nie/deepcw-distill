//! The M5Stack CoreS3's board: the internal I2C bus, the power IC (AXP2101) and the I/O
//! expander (AW9523B) that gate the screen, touch and speaker. Pins and registers are from
//! the published CoreS3 schematic and the chips' datasheets.

use esp_idf_svc::hal::delay::FreeRtos;
use esp_idf_svc::hal::i2c::I2cDriver;

/// Internal I2C bus (I2C0): SCL GPIO 11, SDA GPIO 12.
pub const I2C_SCL: i32 = 11;
pub const I2C_SDA: i32 = 12;

pub const AXP2101: u8 = 0x34;
pub const AW9523: u8 = 0x58;
pub const FT6336: u8 = 0x38;
pub const AW88298: u8 = 0x36;

/// Screen (ILI9342C on SPI2): SCK 36, MOSI 37, CS 3, DC 35; reset on AW9523 P1.1.
pub const LCD_SCK: i32 = 36;
pub const LCD_MOSI: i32 = 37;
pub const LCD_CS: i32 = 3;
pub const LCD_DC: i32 = 35;

// AW9523B registers and the bits used
const AW_OUT0: u8 = 0x02;
const AW_OUT1: u8 = 0x03;
const AW_CFG0: u8 = 0x04;
const AW_CFG1: u8 = 0x05;
const AW_GCR: u8 = 0x11;
const AW_MODE0: u8 = 0x12;
const AW_MODE1: u8 = 0x13;
pub const P0_SPK_EN: u8 = 1 << 2;
const P0_TOUCH: u8 = 1 << 0;
const P1_TP_RST: u8 = 1 << 0;
const P1_LCD_RST: u8 = 1 << 1;

// AXP2101 registers
const AXP_CHIP_ID: u8 = 0x03;
const AXP_LDO_ON0: u8 = 0x90;
const AXP_DLDO1_V: u8 = 0x99;

pub fn write(i2c: &mut I2cDriver, addr: u8, reg: u8, val: u8) -> anyhow::Result<()> {
    i2c.write(addr, &[reg, val], 100)?;
    Ok(())
}

pub fn read(i2c: &mut I2cDriver, addr: u8, reg: u8) -> anyhow::Result<u8> {
    let mut b = [0u8];
    i2c.write_read(addr, &[reg], &mut b, 100)?;
    Ok(b[0])
}

/// Power up the rails the screen and touch need, and take the screen and touch out of
/// reset. Leaves the speaker amplifier off.
pub fn init(i2c: &mut I2cDriver) -> anyhow::Result<()> {
    let id = read(i2c, AXP2101, AXP_CHIP_ID)?;
    log::info!("[board] AXP2101 chip id 0x{id:02x}");
    // ALDO1-4, BLDO1-2 and DLDO1 on (DLDO1 is the backlight); backlight at 3.3 V
    write(i2c, AXP2101, AXP_LDO_ON0, 0xBF)?;
    write(i2c, AXP2101, AXP_DLDO1_V, 28)?;

    // AW9523B: P0.3/P0.4 and P1.2/P1.3 inputs, the rest outputs; port 0 push-pull; all GPIO
    write(i2c, AW9523, AW_CFG0, 0b0001_1000)?;
    write(i2c, AW9523, AW_CFG1, 0b0000_1100)?;
    write(i2c, AW9523, AW_GCR, 0x10)?;
    write(i2c, AW9523, AW_MODE0, 0xFF)?;
    write(i2c, AW9523, AW_MODE1, 0xFF)?;
    // P0.0 high: the touch controller does not answer without it (M5GFX's CoreS3 set-up
    // raises it before touching the FT6336); the speaker amplifier stays off
    let p0 = (read(i2c, AW9523, AW_OUT0)? | P0_TOUCH) & !P0_SPK_EN;
    write(i2c, AW9523, AW_OUT0, p0)?;
    // screen and touch reset: low, then high
    let p1 = read(i2c, AW9523, AW_OUT1)?;
    write(i2c, AW9523, AW_OUT1, p1 & !(P1_LCD_RST | P1_TP_RST))?;
    FreeRtos::delay_ms(20);
    write(i2c, AW9523, AW_OUT1, p1 | P1_LCD_RST | P1_TP_RST)?;
    FreeRtos::delay_ms(120);
    Ok(())
}

/// Backlight level, 0 (off) to 100: DLDO1 between 2.5 and 3.3 V.
pub fn backlight(i2c: &mut I2cDriver, level: u8) -> anyhow::Result<()> {
    if level == 0 {
        let v = read(i2c, AXP2101, AXP_LDO_ON0)?;
        return write(i2c, AXP2101, AXP_LDO_ON0, v & !0x80);
    }
    let code = 20 + (level.min(100) as u32 * 8 / 100) as u8; // 2.5 .. 3.3 V
    write(i2c, AXP2101, AXP_DLDO1_V, code)?;
    let v = read(i2c, AXP2101, AXP_LDO_ON0)?;
    write(i2c, AXP2101, AXP_LDO_ON0, v | 0x80)
}

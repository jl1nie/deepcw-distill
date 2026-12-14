//! Speaker: the AW88298 amplifier on I2S1 (BCK GPIO 34, WS 33, data 13), enabled through the
//! AW9523B (port 0 bit 2). Register values follow M5Unified's CoreS3 speaker set-up (MIT).
//! A thread plays each clip (3200 Hz) upsampled to 16 kHz, so the decode loop is not held up.

use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;

use esp_idf_svc::hal::cpu::Core;
use esp_idf_svc::hal::delay::BLOCK;
use esp_idf_svc::hal::task::thread::ThreadSpawnConfiguration;
use esp_idf_svc::hal::gpio::{InputPin, OutputPin};
use esp_idf_svc::hal::i2c::I2cDriver;
use esp_idf_svc::hal::i2s::config::{Config, DataBitWidth, StdClkConfig, StdConfig, StdGpioConfig, StdSlotConfig, SlotMode};
use esp_idf_svc::hal::i2s::{I2s, I2sDriver, I2sTx};

use crate::board;

pub const RATE: u32 = 16000;
const UP: usize = (RATE / 3200) as usize;

fn amp_reg(i2c: &mut I2cDriver, reg: u8, val: u16) -> anyhow::Result<()> {
    i2c.write(board::AW88298, &[reg, (val >> 8) as u8, val as u8], 100)?;
    Ok(())
}

/// Register 0x06: the sample-rate code (index of the first entry of the table not below
/// rate/2205), with 16-bit stereo I2S.
fn rate_code(rate: u32) -> u16 {
    let tbl = [4u32, 5, 6, 8, 10, 11, 15, 20, 22, 44];
    let r = (rate + 1102) / 2205;
    let i = tbl.iter().position(|&t| t >= r).unwrap_or(tbl.len() - 1);
    0x14C0 | i as u16
}

pub struct Speaker {
    tx: Sender<Arc<Vec<f32>>>,
}

impl Speaker {
    pub fn new(
        i2c: &mut I2cDriver,
        i2s: impl I2s + 'static,
        bck: impl InputPin + OutputPin + 'static,
        ws: impl InputPin + OutputPin + 'static,
        dout: impl OutputPin + 'static,
    ) -> anyhow::Result<Self> {
        let cfg = StdConfig::new(
            Config::default().dma_buffer_count(8).frames_per_buffer(512).auto_clear(true),
            StdClkConfig::from_sample_rate_hz(RATE),
            StdSlotConfig::philips_slot_default(DataBitWidth::Bits16, SlotMode::Stereo),
            StdGpioConfig::default(),
        );
        let mut drv = I2sDriver::<I2sTx>::new_std_tx(i2s, &cfg, bck, dout, None::<esp_idf_svc::hal::gpio::AnyIOPin>, ws)?;
        drv.tx_enable()?;
        // amplifier on, then its registers: boost off; I2S on, not powered down; no AGC or
        // mute; the rate; volume
        let p0 = board::read(i2c, board::AW9523, 0x02)?;
        board::write(i2c, board::AW9523, 0x02, p0 | board::P0_SPK_EN)?;
        amp_reg(i2c, 0x61, 0x0673)?;
        amp_reg(i2c, 0x04, 0x4040)?;
        amp_reg(i2c, 0x05, 0x0008)?;
        amp_reg(i2c, 0x06, rate_code(RATE))?;
        amp_reg(i2c, 0x0C, 0x0064)?;
        log::info!("[audio] AW88298 on, {RATE} Hz, reg 0x06 = 0x{:04x}", rate_code(RATE));

        let (tx, rx) = channel::<Arc<Vec<f32>>>();
        // core 0 (core 1 is the decoder's busy-polling worker), above the main task
        ThreadSpawnConfiguration { name: Some(c"speaker"), stack_size: 8192, priority: 8, pin_to_core: Some(Core::Core0), ..Default::default() }.set()?;
        let spawned = std::thread::Builder::new()
            .stack_size(8192)
            .spawn(move || {
                let mut buf = vec![0u8; 320 * UP * 4];
                for clip in rx {
                    let peak = clip.iter().fold(1e-6f32, |m, &x| m.max(x.abs()));
                    let g = 0.05 * 32767.0 / peak;
                    for (k, blk) in clip.chunks(320).enumerate() {
                        let next = clip.get((k + 1) * 320).copied().unwrap_or(0.0);
                        let mut o = 0;
                        for (i, &a) in blk.iter().enumerate() {
                            let b = blk.get(i + 1).copied().unwrap_or(next);
                            for j in 0..UP {
                                let v = ((a + (b - a) * j as f32 / UP as f32) * g) as i16;
                                let le = v.to_le_bytes();
                                buf[o..o + 2].copy_from_slice(&le);
                                buf[o + 2..o + 4].copy_from_slice(&le);
                                o += 4;
                            }
                        }
                        if drv.write_all(&buf[..o], BLOCK).is_err() {
                            break;
                        }
                    }
                    // silence until the next clip: fill every DMA buffer (8 x 512 frames)
                    buf.fill(0);
                    for _ in 0..(8 * 512 * 4) / buf.len() + 1 {
                        drv.write_all(&buf, BLOCK).ok();
                    }
                }
            });
        ThreadSpawnConfiguration::default().set()?;
        spawned?;
        Ok(Self { tx })
    }

    /// Start playing a clip (3200 Hz samples); returns at once.
    pub fn play(&self, clip: Arc<Vec<f32>>) {
        self.tx.send(clip).ok();
    }
}

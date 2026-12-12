//! WAV input: mono mix of any channel count, integer or float samples.

use crate::decoder::Error;

/// Streaming reader: `read(seconds)` returns the next block at the file's own rate.
pub struct WavReader {
    inner: hound::WavReader<std::io::BufReader<std::fs::File>>,
    pub sample_rate: u32,
    channels: usize,
    pub duration: f64,
    pos: u64,
}

impl WavReader {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self, Error> {
        let inner = hound::WavReader::open(path)?;
        let spec = inner.spec();
        let frames = inner.duration() as u64;
        Ok(Self {
            sample_rate: spec.sample_rate,
            channels: spec.channels as usize,
            duration: frames as f64 / spec.sample_rate as f64,
            pos: 0,
            inner,
        })
    }

    /// Position in the file, s.
    pub fn position(&self) -> f64 {
        self.pos as f64 / self.sample_rate as f64
    }

    /// Up to `seconds` of mono audio; empty at the end of the file.
    pub fn read(&mut self, seconds: f64) -> Result<Vec<f32>, Error> {
        let want = ((seconds * self.sample_rate as f64) as usize).max(1) * self.channels;
        let spec = self.inner.spec();
        let samples: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Float => self.inner.samples::<f32>().take(want).collect::<Result<_, _>>()?,
            hound::SampleFormat::Int => {
                let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
                self.inner.samples::<i32>().take(want).map(|s| s.map(|v| v as f32 * scale)).collect::<Result<_, _>>()?
            }
        };
        let out: Vec<f32> =
            samples.chunks(self.channels).map(|c| c.iter().sum::<f32>() / self.channels as f32).collect();
        self.pos += out.len() as u64;
        Ok(out)
    }
}

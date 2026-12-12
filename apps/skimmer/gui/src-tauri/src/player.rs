//! Monitor output: plays the audio being decoded (a WAV file, or the demo's band) on the
//! default output device. The worker pushes blocks at the source rate as it paces them in real
//! time; they are resampled linearly to the device rate into a queue the device callback
//! drains. The callback waits for 0.25 s of audio before it starts (and again after an
//! underrun), so the worker's 0.1 s steps do not click.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

/// Output gain (f32 bits); 0 = muted.
pub static VOLUME: AtomicU32 = AtomicU32::new(0x3f00_0000); // 0.5

pub fn output_devices() -> Vec<String> {
    cpal::default_host()
        .output_devices()
        .map(|ds| ds.filter_map(|d| d.description().ok().map(|x| x.name().to_string())).collect())
        .unwrap_or_default()
}

pub fn set_volume(v: f32) {
    VOLUME.store(v.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
}

fn volume() -> f32 {
    f32::from_bits(VOLUME.load(Ordering::Relaxed))
}

struct Queue {
    q: VecDeque<f32>,
    primed: bool,
}

pub struct Player {
    _stream: cpal::Stream,
    queue: Arc<Mutex<Queue>>,
    rate_out: f64,
    pos: f64,
    prev: f32,
}

impl Player {
    /// None when there is no usable output device (decoding goes on without sound).
    /// `name`: an output device as `output_devices` lists it; None = the system default.
    pub fn open(name: Option<&str>) -> Option<Self> {
        let host = cpal::default_host();
        let dev = match name {
            Some(n) => host.output_devices().ok()?.find(|d| d.description().map(|x| x.name() == n).unwrap_or(false))?,
            None => host.default_output_device()?,
        };
        let sc = dev.default_output_config().ok()?;
        let ch = sc.channels() as usize;
        let rate_out = sc.sample_rate() as f64;
        let queue = Arc::new(Mutex::new(Queue { q: VecDeque::new(), primed: false }));
        let prime = (0.25 * rate_out) as usize;
        let cfg = sc.config();
        let err = |e| eprintln!("audio output: {e}");
        macro_rules! build {
            ($t:ty, $conv:expr) => {{
                let queue = queue.clone();
                dev.build_output_stream::<$t, _, _>(
                    cfg,
                    move |out: &mut [$t], _| {
                        let conv = $conv;
                        let g = volume();
                        let mut q = queue.lock().unwrap();
                        if !q.primed && q.q.len() >= prime {
                            q.primed = true;
                        }
                        for frame in out.chunks_mut(ch) {
                            let v = if q.primed { q.q.pop_front() } else { None };
                            if v.is_none() {
                                q.primed = false;
                            }
                            let s = conv(v.unwrap_or(0.0) * g);
                            frame.iter_mut().for_each(|x| *x = s);
                        }
                    },
                    err,
                    None,
                )
            }};
        }
        let stream = match sc.sample_format() {
            cpal::SampleFormat::F32 => build!(f32, |v: f32| v.clamp(-1.0, 1.0)),
            cpal::SampleFormat::I16 => build!(i16, |v: f32| (v.clamp(-1.0, 1.0) * 32767.0) as i16),
            cpal::SampleFormat::I32 => build!(i32, |v: f32| (v.clamp(-1.0, 1.0) as f64 * 2147483647.0) as i32),
            cpal::SampleFormat::U16 => build!(u16, |v: f32| ((v.clamp(-1.0, 1.0) + 1.0) * 32767.5) as u16),
            _ => return None,
        }
        .ok()?;
        stream.play().ok()?;
        Some(Self { _stream: stream, queue, rate_out, pos: 0.0, prev: 0.0 })
    }

    /// Queue a block recorded at `rate_in`.
    pub fn push(&mut self, x: &[f32], rate_in: f64) {
        if x.is_empty() {
            return;
        }
        let step = rate_in / self.rate_out;
        let mut out = Vec::with_capacity((x.len() as f64 / step) as usize + 2);
        // sample i of [prev, x...] sits at i; pos is where the next output falls
        while self.pos < x.len() as f64 {
            let i = self.pos.floor() as usize;
            let fr = (self.pos - i as f64) as f32;
            let a = if i == 0 { self.prev } else { x[i - 1] };
            out.push(a + (x[i] - a) * fr);
            self.pos += step;
        }
        self.pos -= x.len() as f64;
        self.prev = x[x.len() - 1];
        let mut q = self.queue.lock().unwrap();
        q.q.extend(out);
        let cap = self.rate_out as usize; // at most 1 s behind
        if q.q.len() > cap {
            let n = q.q.len() - cap;
            q.q.drain(..n);
        }
    }

    pub fn clear(&mut self) {
        self.queue.lock().unwrap().q.clear();
    }
}

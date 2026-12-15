//! Optional time per part of the work, for profiling on a device. Off (and free) until a
//! clock is installed with [`set_clock`].

use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

/// The parts timed.
#[derive(Clone, Copy)]
pub enum Part {
    /// spectrogram frames (the DFT)
    Spec = 0,
    /// front-end 3x3 patches
    Patches,
    /// every linear layer (front-end convs included)
    Linear,
    /// attention scores and sums, RoPE
    Attend,
    /// GLU and the depthwise conv
    Depthwise,
    /// layer norms
    Norm,
    /// a whole model step
    Step,
    /// inside attention, summed over both jobs: keys and values gathered (RoPE)
    AttGather,
    /// scores and softmax
    AttScore,
    /// weighted sums of values
    AttSum,
    /// inside int8 linear layers: inputs to int8
    LinQuant,
    /// int8 linear layers: the dot products (both jobs, wall time)
    LinDot,
    /// SiLU in the feed-forward blocks
    FfnAct,
    /// noise estimate and log1p of the spectrogram (decoder)
    Noise,
    /// greedy CTC and the rest of a decoder step outside the model
    Emit,
    /// the channel filter (front end)
    Steer,
    /// finding and following the station (front end)
    Lock,
    /// the model's front end as a whole (patches, convs, ReLU, reshapes, input projection)
    ModelFront,
    /// the encoder layers as a whole (everything between front end and output)
    Layers,
    /// the output as a whole (norm, classifier, log-softmax, prosign fold)
    Output,
    /// inside the model's front end: ReLU + transpose after each conv, the flatten, buffers
    FrontReshape,
}

pub const NAMES: [&str; 21] = ["spectrogram", "front-end patches", "linear layers", "attention", "GLU + depthwise", "layer norms", "model step", "  attention: gather (both cores)", "  attention: scores (both cores)", "  attention: sums (both cores)", "  linear: inputs to int8", "  linear: dot products", "feed-forward SiLU", "noise estimate + log1p", "CTC emit", "channel filter", "lock", "  step: front end (all)", "  step: encoder layers (all)", "  step: output (all)", "  front end: reshapes"];

static CLOCK: AtomicUsize = AtomicUsize::new(0);
// microseconds, wrapping after 71 minutes: take() them often
static TOTAL: [AtomicU32; 21] = [const { AtomicU32::new(0) }; 21];
static COUNT: [AtomicU32; 21] = [const { AtomicU32::new(0) }; 21];

/// A clock in microseconds.
pub fn set_clock(f: fn() -> u64) {
    CLOCK.store(f as usize, Relaxed);
}

#[inline]
pub fn now() -> u64 {
    let f = CLOCK.load(Relaxed);
    if f == 0 {
        return 0;
    }
    // SAFETY: only set_clock stores here, from a `fn() -> u64`
    let f: fn() -> u64 = unsafe { core::mem::transmute(f) };
    f()
}

#[inline]
pub fn add(p: Part, since: u64) {
    if CLOCK.load(Relaxed) != 0 {
        TOTAL[p as usize].fetch_add((now() - since) as u32, Relaxed);
        COUNT[p as usize].fetch_add(1, Relaxed);
    }
}

/// Microseconds spent in each part since the last call, in [`NAMES`] order; resets them.
pub fn take() -> [u64; 21] {
    core::array::from_fn(|i| TOTAL[i].swap(0, Relaxed) as u64)
}

/// How many times each part was timed since the last call, in [`NAMES`] order; resets them.
pub fn take_counts() -> [u32; 21] {
    core::array::from_fn(|i| COUNT[i].swap(0, Relaxed))
}

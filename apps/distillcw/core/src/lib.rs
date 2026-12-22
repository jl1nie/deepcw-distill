//! DeepCW skimmer engine: everything except the window. Ports of the Python reference
//! (`deepcw_gui/engine.py`, `deepcw_gui/audio.py`, `scripts/stream_decode.py`,
//! `deepcw_distill/qsosim.py: Steer`), checked against it by `tests/golden.rs`
//! (data from `scripts/make_distillcw_golden.py`).

pub mod contest;
pub mod decoder;
pub mod demo;
pub mod engine;
pub mod fir;
pub mod keying;
pub mod monitor;
pub mod resample;
#[cfg(feature = "tiny")]
pub mod simd;
pub mod sp;
pub mod steer;
pub mod stitch;
pub mod ui;
pub mod wav;
pub mod wide;

/// The model's sample rate.
pub const FS: usize = 3200;

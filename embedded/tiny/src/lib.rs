//! A streaming CW decoder for small devices (the ESP32-S3 of an M5Stack CoreS3; see
//! `docs/en/esp32.md`).
//!
//! The model is a DistillCW streaming student written by `scripts/export_tiny.py` as a
//! `.dcwt` blob, run chunk by chunk ([`model`]) with the operations of
//! `deepcw_distill/streaming.py`. Around it, [`decoder::Decoder`] does what
//! `distillcw_core::decoder::StreamingDecoder` does: spectrogram frames as audio arrives,
//! the noise estimate over the past 6 s, greedy CTC with confidence, and the reset after 4 s
//! without a character. The two give the same text (`tests/vs_onnx.rs`).
//!
//! `no_std` with `alloc`; floating-point maths from `libm`.

#![no_std]

extern crate alloc;

pub mod blob;
pub mod decoder;
pub mod front;
pub mod model;
pub mod mute;
mod ops;
pub mod prof;
pub mod resample;
pub mod spec;
pub mod testsig;

/// Audio rate, Hz.
pub const FS: usize = 3200;
/// Output frame, s (encoder rate).
pub const FRAME_S: f64 = 0.03;
/// The 42-class contract: `, . / 0-9 ? A-Z` and the space; 41 is the CTC blank.
pub const CHARS: &[u8; 41] = b",./0123456789?ABCDEFGHIJKLMNOPQRSTUVWXYZ ";
pub const BLANK: usize = 41;
pub const N42: usize = 42;

pub use ops::{dot_i8_plain, set_dot, set_dot_i8, clear_dot_i8_rows, set_dot_i8_rows, set_par2, set_silu, set_exp, set_sigmoid, silu, sigmoid, DotRows, Par2};

/// The dot product the model's matrix multiplies use (for device benchmarks).
/// For device benchmarks only.
#[doc(hidden)]
pub use ops::{exp as bench_exp, QLin};

/// For device benchmarks only: symmetric int8 of `x` into `q`, returns the scale.
#[doc(hidden)]
pub fn bench_quantize(x: &[f32], q: &mut [i8]) -> f32 {
    ops::quantize_row(x, q)
}

pub fn bench_dot(a: &[f32], b: &[f32]) -> f32 {
    ops::dot(a, b)
}

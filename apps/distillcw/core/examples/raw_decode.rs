//! The decoder alone on a 3200 Hz WAV (no detector, no channel filter, no shift to 800 Hz):
//! `cargo run --release --example raw_decode -- MODEL FILE.wav`.
use distillcw_core::decoder::{Model, StreamingDecoder};

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let a: Vec<String> = std::env::args().collect();
    let model = if a[1].ends_with(".dcwt") { Model::from_dcwt(&std::fs::read(&a[1])?)? } else { Model::load(&a[1])? };
    let mut r = hound::WavReader::open(&a[2])?;
    assert_eq!(r.spec().sample_rate, 3200);
    let x: Vec<f32> = match r.spec().sample_format {
        hound::SampleFormat::Int => r.samples::<i16>().map(|s| s.map(|v| v as f32 / 32768.0)).collect::<Result<_, _>>()?,
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
    };
    let mut d = StreamingDecoder::new(model, Some(4.0));
    let mut out = String::new();
    for b in x.chunks(1600) {
        out += &d.push(b)?;
    }
    out += &d.flush()?;
    println!("{out}");
    Ok(())
}

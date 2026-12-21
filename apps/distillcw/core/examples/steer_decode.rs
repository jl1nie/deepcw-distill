//! A 3200 Hz WAV through the channel filter (`Steer`) alone, then the decoder:
//! `cargo run --release --example steer_decode -- MODEL FILE.wav HZ BW`.
use distillcw_core::decoder::{Model, StreamingDecoder};
use distillcw_core::steer::Steer;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let a: Vec<String> = std::env::args().collect();
    let model = if a[1].ends_with(".dcwt") { Model::from_dcwt(&std::fs::read(&a[1])?)? } else { Model::load(&a[1])? };
    let mut r = hound::WavReader::open(&a[2])?;
    let x: Vec<f32> = r.samples::<i16>().map(|s| s.map(|v| v as f32 / 32768.0)).collect::<Result<_, _>>()?;
    let (f, bw): (f64, f64) = (a[3].parse()?, a[4].parse()?);
    let mut st = Steer::new(f, bw / 2.0, 800.0);
    let mut d = StreamingDecoder::new(model, Some(4.0));
    let mut out = String::new();
    for b in x.chunks(320) {
        let (y, _) = st.process(b);
        out += &d.push(&y)?;
    }
    out += &d.flush()?;
    println!("{out}");
    Ok(())
}

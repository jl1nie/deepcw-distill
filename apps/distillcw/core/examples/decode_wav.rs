//! Decode one station in a WAV file with the streaming model (the minimal example of
//! docs/en/model.md):
//!
//!     cargo run --release -p distillcw-core --example decode_wav -- ../../models/s3/h0/h0.dcwt recording.wav

use distillcw_core::{
    decoder::{Model, StreamingDecoder},
    resample::Resampler,
    wav::WavReader,
};

fn main() -> Result<(), distillcw_core::decoder::Error> {
    let args: Vec<String> = std::env::args().collect();
    let (model_path, wav_path) = (&args[1], &args[2]);

    let model = Model::load(model_path)?; // a .dcwt (an .onnx reads model_path + ".json" too and needs the `ort` feature)
    // reset after 4 s with no character, for a model that needs it (not H0b: Meta::needs_idle_reset)
    let reset = model.meta.needs_idle_reset().then_some(4.0);
    let mut dec = StreamingDecoder::new(model, reset);
    dec.events = Some(vec![]); // record each character's time and probability

    let mut wav = WavReader::open(wav_path)?;
    let mut rs = Resampler::new(wav.sample_rate as f64); // to 3200 Hz
    loop {
        let block = wav.read(0.1)?;
        if block.is_empty() {
            break;
        }
        print!("{}", dec.push(&rs.process(&block))?);
    }
    print!("{}", dec.flush()?);
    println!("\n\n{}", dec.result());

    for e in dec.events.take().unwrap_or_default() {
        if e.ch != " " {
            println!("{:>7.2} s  {}  p = {:.2}", e.frame as f64 * 0.03, e.ch, e.prob);
        }
    }
    Ok(())
}

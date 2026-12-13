//! DeepCW's stitcher against its Python reference: DISTILLCW_STITCH_WAV=file.wav
//! DISTILLCW_STITCH_MODEL=model.onnx cargo test --release --test stitch -- --ignored --nocapture
//! prints the streamed transcript (compare with decode_morse.py's step() output).
#[test]
#[ignore]
fn stitch_wav() {
    let (Ok(wav), Ok(model)) = (std::env::var("DISTILLCW_STITCH_WAV"), std::env::var("DISTILLCW_STITCH_MODEL")) else { return };
    let mut r = distillcw_core::wav::WavReader::open(&wav).unwrap();
    assert_eq!(r.sample_rate, 3200);
    let x = r.read(1e6).unwrap();
    let m = distillcw_core::decoder::Model::load(&model).unwrap();
    let mut d = distillcw_core::decoder::StreamingDecoder::new(m, None);
    let mut out = String::new();
    for c in x.chunks(320) {
        out += &d.push(c).unwrap();
    }
    println!("STITCH[{out}]");
}

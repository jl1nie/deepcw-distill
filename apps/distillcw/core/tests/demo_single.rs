//! The demo's contest run in single mode: the decoder stays with the station we answer.

use std::path::PathBuf;

use distillcw_core::contest::Contest;
use distillcw_core::decoder::Model;
use distillcw_core::demo::{Demo, Pitch, State};
use distillcw_core::engine::{Config, Engine};

#[test]
fn the_channel_is_kept_while_we_send() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../models/s3/h0/h0.dcwt");
    let mut answered = 0;
    for seed in [3, 5] {
        let mut d = Demo::with_contest(seed, "XX9DX", 25.0, 3.0, 2, 5, vec![], Pitch::single(), Some(Contest::default()));
        let mut e = Engine::new(Model::load_as(&p, false).unwrap(), Config { lo: 390.0, hi: 1010.0, ..Config::default() });
        e.set_single_auto();
        let mut was = false;
        while d.t() < 120.0 {
            let (rx, _) = d.audio();
            e.push(&rx).unwrap();
            e.wf_rows.clear();
            d.listen(&mut e).unwrap();
            // the moment our answer ends
            let sending = d.op.state == State::Exchange && d.op.tx_end > d.t();
            if was && !sending && d.op.state == State::Exchange {
                let f = d.op.lock_f.unwrap();
                assert!(e.channels.first().is_some_and(|c| (c.f - f).abs() <= 30.0), "seed {seed}, {:.1} s: {f:.0} Hz, {:?}", d.t(), e.channels.first().map(|c| c.f));
                answered += 1;
            }
            was = sending;
        }
    }
    assert!(answered >= 10, "{answered}");
}

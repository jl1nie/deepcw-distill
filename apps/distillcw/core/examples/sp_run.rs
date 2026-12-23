//! The contest demo in search and pounce (`sp`): QSOs an hour and calls won, by when we call.
//!
//!     cargo run --release -p distillcw-core --example sp_run -- [MINUTES] [SEEDS] [oracle,human,confirmed,peek] [alone] [NEARBY]
//!
//! `alone`: no operator zero-beats the runner; the decoder finds him by his call (`Sp::alone`).
//! NEARBY, e.g. `1-4`: other runners put beside ours (`Sp::nearby`).
use distillcw_core::decoder::Model;
use distillcw_core::demo::Pitch;
use distillcw_core::engine::{Config, Engine};
use distillcw_core::resample::Resampler;
use distillcw_core::sp::{Sp, When};

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let a: Vec<String> = std::env::args().collect();
    let minutes: f64 = a.get(1).map_or(20.0, |v| v.parse().unwrap());
    let seeds: u64 = a.get(2).map_or(3, |v| v.parse().unwrap());
    let modes: Vec<When> = a.get(3).map_or("oracle,human,confirmed,peek", |v| v.as_str()).split(',').map(|m| m.parse().unwrap()).collect();
    let nearby = a.iter().skip(4).find(|v| v.contains('-')).map_or((0, 0), |v| v.split_once('-').map(|(x, y)| (x.parse().unwrap(), y.parse().unwrap())).expect("NEARBY as 2-4"));
    let model = Model::from_dcwt_int8(include_bytes!("../../../../models/s3/h0/h0.dcwt"))?;
    let band = Pitch::single().band();
    println!("{minutes} min x {seeds} seeds each");
    println!("{:>10} {:>6} {:>6} {:>6} {:>7} {:>6} {:>6} {:>8} {:>10} {:>9}", "when", "QSO/h", "QSOs", "busts", "chances", "calls", "won", "won %", "delay p50", "off-turn");
    let mut lines = vec![];
    for when in modes {
        let (mut q, mut b, mut c, mut wn, mut off, mut d, mut t, mut ch) = (0, 0, 0, 0, 0, vec![], 0.0, 0);
        let (mut runners, mut nf, mut wl, mut fs) = (0, 0, 0, vec![]);
        let (mut others, mut silent) = (0, 0);
        // DISTILLCW_SP_SEED0=N: seeds from N on (to run them in parallel)
        let s0: u64 = std::env::var("DISTILLCW_SP_SEED0").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        for seed in s0..s0 + seeds {
            let mut sp = Sp::new(seed, "JL1NIE", 28.0, when);
            sp.alone = a.iter().skip(4).any(|v| v == "alone");
            sp.nearby = nearby;
            let mut e = Engine::new(model.clone(), Config { lo: band.0, hi: band.1, bw: std::env::var("DISTILLCW_SP_BW").ok().and_then(|v| v.parse().ok()).unwrap_or(Config::default().bw), ..Config::default() });
            let mut rs = Resampler::new(distillcw_core::FS as f64);
            while sp.t() < minutes * 60.0 {
                let (x, _) = sp.audio();
                e.push(&rs.process(&x))?;
                sp.listen(&mut e)?;
            }
            let s = &sp.stats;
            q += s.qsos;
            b += s.busts;
            c += s.calls;
            wn += s.wins;
            off += s.off_turn;
            others += s.others;
            silent += s.silent;
            lines.push((s.exch_wrong, s.agn, s.no_state, s.missed_answer));
            eprintln!("PERSEED {when:?} {seed} {:.2} {} {} {} {} {} {}", s.qsos as f64 * 3600.0 / sp.t(), s.agn, s.exch_wrong, s.state_heard, s.call_mended, s.busts, s.qsos);
            eprintln!("{when:?} seed {seed}: time tuning/hunting/calling/logged {:.0}/{:.0}/{:.0}/{:.0} s", s.time_in[0], s.time_in[1], s.time_in[2], s.time_in[3]);
            ch += s.chances;
            runners += s.runners;
            nf += s.not_found;
            wl += s.wrong_lock;
            fs.extend(s.find_s.iter().copied());
            d.extend(s.delays.iter().copied());
            t += sp.t();
        }
        d.sort_by(f64::total_cmp);
        let med = if d.is_empty() { f64::NAN } else { d[d.len() / 2] };
        println!(
            "{:>10} {:>6.1} {:>6} {:>6} {:>7} {:>6} {:>6} {:>7.0}% {:>9.2}s {:>9}",
            format!("{when:?}"),
            q as f64 * 3600.0 / t,
            q,
            b,
            ch,
            c,
            wn,
            100.0 * wn as f64 / c.max(1) as f64,
            med,
            off
        );
        let sum = |f: fn(&(usize, usize, usize, usize)) -> usize| lines.iter().map(f).sum::<usize>();
        println!("{:>10} after a win: wrong state {}, AGN? {}, no state after AGN? {}, answer not read {}", "", sum(|x| x.0), sum(|x| x.1), sum(|x| x.2), sum(|x| x.3) - sum(|x| x.2));
        lines.clear();
        println!("{:>10} runners {runners}, QSOs with one who answered our call to another {others}, left with nothing copied {silent}", "");
        if !fs.is_empty() || nf > 0 {
            fs.sort_by(f64::total_cmp);
            println!("{:>10} runners {runners}: found {} (median {:.1} s after we came), on another's carrier {wl}, not found {nf}", "", fs.len(), fs[fs.len() / 2]);
        }
    }
    Ok(())
}

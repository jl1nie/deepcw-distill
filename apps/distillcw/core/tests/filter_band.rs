//! The detector's band and channel count from the radio's IF filter (`engine::filter_band`).
use distillcw_core::engine::{filter_band, MAX_PITCH};

#[test]
fn inside_the_passband() {
    // 500 Hz at 700 Hz: a tenth of the width off each edge, 9 channels of 50 Hz
    assert_eq!(filter_band(700.0, 500.0, 50.0), (500.0, 900.0, 9));
    // narrow filters keep 25 Hz off each edge, and the band at least 100 Hz wide
    assert_eq!(filter_band(700.0, 250.0, 50.0), (600.0, 800.0, 5));
    assert_eq!(filter_band(600.0, 100.0, 50.0), (550.0, 650.0, 3));
    // wide filters: the model's range, never more than 12 channels
    let (lo, hi, n) = filter_band(700.0, 2400.0, 50.0);
    assert_eq!((lo, hi, n), (100.0, MAX_PITCH, 12));
    // 25 Hz channels fit twice as many
    assert_eq!(filter_band(700.0, 250.0, 25.0).2, 9);
}

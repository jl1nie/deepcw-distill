//! distillcw-tiny's int8 dot products and SiLU in SIMD, installed at run time on an x86-64 CPU
//! (`set_dot_i8`, `set_dot_i8_rows`, `set_silu`; the CoreS3 installs its own the same way): AVX2
//! where the CPU has it, else SSSE3 (the Atoms without AVX2: Goldmont Plus, Tremont; their SiLU
//! needs SSE4.1, which they have). The release is built for plain x86-64, where the compiler may
//! use SSE2 only.
//!
//! Each pair of int8 products goes through `pmaddubsw` (unsigned × signed, summed in 16 bits):
//! `a` is made unsigned as |a| and its sign moved onto `b` (`psignb`). The model's int8 values
//! lie in -127..=127 (`quantize_row`, and the weights alike), so a pair sums to at most 2·127² =
//! 32 258 and never saturates: the sums are exactly the plain product's. The SiLU is tiny's own
//! `exp` with the same operations in each lane: the same results to the bit.
//! `DISTILLCW_SIMD=off` leaves the plain ones in place; `=ssse3` takes the 128-bit ones on a CPU
//! with AVX2 too (to time what an Atom gets); `=avx2` installs AVX2 without asking the CPU
//! (Rosetta 2 runs AVX2 but does not report it; elsewhere a CPU without it stops on the first
//! product).

/// A set of products: the dot product, the rows, and the SiLU (none: tiny's own).
#[derive(Clone, Copy)]
struct Kit {
    name: &'static str,
    dot: fn(&[i8], &[i8]) -> i32,
    rows: distillcw_tiny::DotRows,
    silu: Option<fn(&mut [f32])>,
    /// exp and sigmoid over a slice (the softmax, the GLU); with `silu` or neither
    exp_sig: Option<(fn(&mut [f32]), fn(&mut [f32]))>,
}

/// The candidates in order of preference, those this CPU has. `DISTILLCW_SIMD` picks one:
/// `off`, `vnni`, `ssse3` (if the CPU has it), or `avx2` (without asking the CPU: Rosetta 2).
#[allow(unused_mut)]
fn candidates() -> Vec<Kit> {
    let asked = std::env::var("DISTILLCW_SIMD").unwrap_or_default();
    let mut v = vec![];
    if asked == "off" {
        return v;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let ex2 = Some((avx2::exp as fn(&mut [f32]), avx2::sigmoid as fn(&mut [f32])));
        let vnni = Kit { name: "AVX-VNNI", dot: vnni::dot, rows: vnni::rows, silu: Some(avx2::silu), exp_sig: ex2 };
        let avx2 = Kit { name: "AVX2", dot: avx2::dot, rows: avx2::rows, silu: Some(avx2::silu), exp_sig: ex2 };
        let sse = Kit { name: "SSSE3", dot: sse::dot, rows: sse::rows, silu: Some(sse::silu), exp_sig: Some((sse::exp, sse::sigmoid)) };
        match asked.as_str() {
            "vnni" if vnni::available() => v.push(vnni),
            "avx2" => v.push(avx2),
            "ssse3" if sse::available() => v.push(sse),
            "vnni" | "ssse3" => {}
            _ => {
                if vnni::available() {
                    v.push(vnni);
                }
                if avx2::available() {
                    v.push(avx2);
                }
                if sse::available() {
                    v.push(sse);
                }
            }
        }
    }
    v
}

/// The kit gives the plain results on fixed inputs (a product that is wrong on some CPU, or a
/// CPU that misreports, falls through to the next).
fn checks(k: &Kit) -> bool {
    let mut x = 0x2545_f491u32;
    let mut r = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        ((x % 255) as i32 - 127) as i8
    };
    let (n, stride, nr) = (144usize, 160usize, 7usize);
    let a: Vec<i8> = (0..n + 16).map(|_| r()).collect();
    let b: Vec<i8> = (0..stride * nr + 16).map(|_| r()).collect();
    let mut out = vec![0i32; nr];
    (k.rows)(&a[..n], &b, stride, &mut out);
    let rows_ok = out.iter().enumerate().all(|(t, &o)| o == distillcw_tiny::dot_i8_plain(&a[..n], &b[t * stride..t * stride + n]));
    let dot_ok = [0usize, 5, 16, 37, 64, 129].iter().all(|&m| (k.dot)(&a[..m], &b[..m]) == distillcw_tiny::dot_i8_plain(&a[..m], &b[..m]));
    let same = |f: fn(&mut [f32]), g: fn(f32) -> f32| {
        let v: Vec<f32> = (-400..400).map(|i| i as f32 * 0.237).chain([f32::NAN, f32::NEG_INFINITY, f32::INFINITY, 1e30, -1e30, 88.5, -87.5]).collect();
        let mut w = v.clone();
        f(&mut w);
        v.iter().zip(&w).all(|(a, b)| {
            let e = g(*a);
            e.to_bits() == b.to_bits() || (e.is_nan() && b.is_nan())
        })
    };
    let silu_ok = k.silu.is_none_or(|f| same(f, distillcw_tiny::silu));
    let es_ok = k.exp_sig.is_none_or(|(e, sg)| same(e, distillcw_tiny::bench_exp) && same(sg, distillcw_tiny::sigmoid));
    rows_ok && dot_ok && silu_ok && es_ok
}

static CHOSEN: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

/// Install the fastest products this CPU has that pass the check; once per process, before the
/// model runs.
pub fn install() {
    CHOSEN.get_or_init(|| {
        for k in candidates() {
            if checks(&k) {
                distillcw_tiny::set_dot_i8(k.dot);
                distillcw_tiny::set_dot_i8_rows(k.rows);
                if let Some(f) = k.silu {
                    distillcw_tiny::set_silu(f);
                }
                if let Some((e, sg)) = k.exp_sig {
                    distillcw_tiny::set_exp(e);
                    distillcw_tiny::set_sigmoid(sg);
                }
                return k.name;
            }
            eprintln!("distillcw: the {} products gave wrong sums on this CPU; not used", k.name);
        }
        "plain"
    });
}

/// Which products are in use, for the program's start-up line.
pub fn name() -> &'static str {
    install();
    CHOSEN.get().copied().unwrap_or("plain")
}

#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use std::arch::x86_64::*;

    /// The CPU has AVX2, or `DISTILLCW_SIMD=avx2` says so.
    pub fn available() -> bool {
        std::is_x86_feature_detected!("avx2") || std::env::var("DISTILLCW_SIMD").is_ok_and(|v| v == "avx2")
    }

    /// `a · b` over `min(a.len(), b.len())`. Installed only once AVX2 is detected.
    pub fn dot(a: &[i8], b: &[i8]) -> i32 {
        // SAFETY: `install` puts this in place only on a CPU with AVX2
        unsafe { dot_avx2(a, b) }
    }

    /// `out[t] = a · b[t·stride..t·stride + a.len()]` (distillcw-tiny's `DotRows`: `a.len()` a
    /// multiple of 16). Four rows at a time: `a` is loaded and split into |a| and its sign once
    /// for the four, and their four sums are reduced together.
    pub fn rows(a: &[i8], b: &[i8], stride: usize, out: &mut [i32]) {
        let n = a.len();
        assert!(n % 16 == 0 && (out.is_empty() || b.len() >= (out.len() - 1) * stride + n));
        // SAFETY: AVX2 as `dot`; every row read lies within b (asserted)
        unsafe { rows_avx2(a, b, stride, out) }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn rows_avx2(a: &[i8], b: &[i8], stride: usize, out: &mut [i32]) {
        let n = a.len();
        let ones = _mm256_set1_epi16(1);
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut t = 0;
        while t + 4 <= out.len() {
            let r = [0, 1, 2, 3].map(|k| unsafe { bp.add((t + k) * stride) });
            let mut acc = [_mm256_setzero_si256(); 4];
            let mut i = 0;
            while i + 32 <= n {
                // SAFETY: i + 32 <= n bytes of a and of each row
                let va = unsafe { _mm256_loadu_si256(ap.add(i) as *const __m256i) };
                let ua = _mm256_sign_epi8(va, va);
                for k in 0..4 {
                    let vb = unsafe { _mm256_loadu_si256(r[k].add(i) as *const __m256i) };
                    let pairs = _mm256_maddubs_epi16(ua, _mm256_sign_epi8(vb, va));
                    acc[k] = _mm256_add_epi32(acc[k], _mm256_madd_epi16(pairs, ones));
                }
                i += 32;
            }
            if i < n {
                // the last 16 (n is a multiple of 16)
                let va = unsafe { _mm_loadu_si128(ap.add(i) as *const __m128i) };
                let ua = _mm_sign_epi8(va, va);
                for k in 0..4 {
                    let vb = unsafe { _mm_loadu_si128(r[k].add(i) as *const __m128i) };
                    let pairs = _mm_maddubs_epi16(ua, _mm_sign_epi8(vb, va));
                    let s = _mm_madd_epi16(pairs, _mm_set1_epi16(1));
                    acc[k] = _mm256_add_epi32(acc[k], _mm256_castsi128_si256(s));
                }
            }
            // the four rows' eight lanes each, to four sums
            let h = |v: __m256i| _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            let s01 = _mm_hadd_epi32(h(acc[0]), h(acc[1]));
            let s23 = _mm_hadd_epi32(h(acc[2]), h(acc[3]));
            let s = _mm_hadd_epi32(s01, s23);
            // SAFETY: t + 4 <= out.len()
            unsafe { _mm_storeu_si128(out.as_mut_ptr().add(t) as *mut __m128i, s) };
            t += 4;
        }
        while t < out.len() {
            out[t] = unsafe { dot_avx2(a, &b[t * stride..t * stride + n]) };
            t += 1;
        }
    }

    /// `v = silu(v)` for every value, eight at a time: distillcw-tiny's `silu` (its own `exp`),
    /// the same operations in the same order in each lane (no fused multiply-adds), so the
    /// same results to the bit.
    pub fn silu(v: &mut [f32]) {
        // SAFETY: as `dot`
        unsafe { silu_avx2(v) }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn silu_avx2(v: &mut [f32]) {
        let n = v.len() / 8 * 8;
        for c in v[..n].chunks_exact_mut(8) {
            // SAFETY: 8 floats
            let x = unsafe { _mm256_loadu_ps(c.as_ptr()) };
            let e = exp8(_mm256_sub_ps(_mm256_setzero_ps(), x));
            let one = _mm256_set1_ps(1.0);
            let y = _mm256_mul_ps(x, _mm256_div_ps(one, _mm256_add_ps(one, e)));
            unsafe { _mm256_storeu_ps(c.as_mut_ptr(), y) };
        }
        for x in &mut v[n..] {
            *x = distillcw_tiny::silu(*x);
        }
    }

    /// `v = exp(v)` for every value (distillcw-tiny's `exp`, eight at a time).
    pub fn exp(v: &mut [f32]) {
        // SAFETY: as `dot`
        unsafe { map8(v, |x| exp8(x), distillcw_tiny::bench_exp) }
    }

    /// `v = 1 / (1 + exp(-v))` for every value (distillcw-tiny's `sigmoid`).
    pub fn sigmoid(v: &mut [f32]) {
        // SAFETY: as `dot`
        unsafe {
            map8(
                v,
                |x| {
                    let one = _mm256_set1_ps(1.0);
                    _mm256_div_ps(one, _mm256_add_ps(one, exp8(_mm256_sub_ps(_mm256_setzero_ps(), x))))
                },
                distillcw_tiny::sigmoid,
            )
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn map8(v: &mut [f32], f: impl Fn(__m256) -> __m256, tail: fn(f32) -> f32) {
        let n = v.len() / 8 * 8;
        for c in v[..n].chunks_exact_mut(8) {
            // SAFETY: 8 floats
            unsafe { _mm256_storeu_ps(c.as_mut_ptr(), f(_mm256_loadu_ps(c.as_ptr()))) };
        }
        for x in &mut v[n..] {
            *x = tail(*x);
        }
    }

    /// distillcw-tiny's `ops::exp` in eight lanes: its branches as selects.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn exp8(x: __m256) -> __m256 {
        const LOG2E: f32 = core::f32::consts::LOG2_E;
        const LN2_HI: f32 = 0.693_145_75;
        const LN2_LO: f32 = 1.428_606_8e-6;
        const C6: f32 = 1.0 / 720.0;
        const C5: f32 = 1.0 / 120.0;
        const C4: f32 = 1.0 / 24.0;
        const C3: f32 = 1.0 / 6.0;
        let set = _mm256_set1_ps;
        let y = _mm256_mul_ps(x, set(LOG2E));
        // (y >= 0 ? y + 0.5 : y - 0.5) as i32: truncation
        let ge = _mm256_cmp_ps(y, _mm256_setzero_ps(), _CMP_GE_OQ);
        let yr = _mm256_blendv_ps(_mm256_sub_ps(y, set(0.5)), _mm256_add_ps(y, set(0.5)), ge);
        let k = _mm256_cvttps_epi32(yr);
        let kf = _mm256_cvtepi32_ps(k);
        let r = _mm256_sub_ps(_mm256_sub_ps(x, _mm256_mul_ps(kf, set(LN2_HI))), _mm256_mul_ps(kf, set(LN2_LO)));
        let mut p = _mm256_add_ps(set(C5), _mm256_mul_ps(r, set(C6)));
        p = _mm256_add_ps(set(C4), _mm256_mul_ps(r, p));
        p = _mm256_add_ps(set(C3), _mm256_mul_ps(r, p));
        p = _mm256_add_ps(set(0.5), _mm256_mul_ps(r, p));
        p = _mm256_add_ps(set(1.0), _mm256_mul_ps(r, p));
        p = _mm256_add_ps(set(1.0), _mm256_mul_ps(r, p));
        // k <= 127: p · 2^k; k > 127: p · 2^127 · 2^(k - 127)
        let e127 = _mm256_set1_epi32(127);
        let lo = _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k, e127), 23)));
        let hi = _mm256_mul_ps(_mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_set1_epi32(254 << 23))), _mm256_castsi256_ps(_mm256_slli_epi32(k, 23)));
        let big = _mm256_castsi256_ps(_mm256_cmpgt_epi32(k, e127));
        let mut res = _mm256_blendv_ps(lo, hi, big);
        // NaN stays itself; then x > 88.7 is infinite and x < -87.3 zero
        res = _mm256_blendv_ps(res, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
        res = _mm256_blendv_ps(res, set(f32::INFINITY), _mm256_cmp_ps(x, set(88.7), _CMP_GT_OQ));
        _mm256_blendv_ps(res, _mm256_setzero_ps(), _mm256_cmp_ps(x, set(-87.3), _CMP_LT_OQ))
    }

    #[target_feature(enable = "avx2")]
    unsafe fn dot_avx2(a: &[i8], b: &[i8]) -> i32 {
        let n = a.len().min(b.len());
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_si256();
        let mut i = 0;
        while i + 32 <= n {
            // SAFETY: i + 32 <= n bytes of both (unaligned loads)
            let va = unsafe { _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i) };
            let vb = unsafe { _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i) };
            let pairs = _mm256_maddubs_epi16(_mm256_sign_epi8(va, va), _mm256_sign_epi8(vb, va));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, ones));
            i += 32;
        }
        if i + 16 <= n {
            // SAFETY: i + 16 <= n
            let va = unsafe { _mm_loadu_si128(a.as_ptr().add(i) as *const __m128i) };
            let vb = unsafe { _mm_loadu_si128(b.as_ptr().add(i) as *const __m128i) };
            let pairs = _mm_maddubs_epi16(_mm_sign_epi8(va, va), _mm_sign_epi8(vb, va));
            acc = _mm256_add_epi32(acc, _mm256_castsi128_si256(_mm_madd_epi16(pairs, _mm_set1_epi16(1))));
            i += 16;
        }
        let s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
        let mut sum = _mm_cvtsi128_si32(s);
        while i < n {
            sum += a[i] as i32 * b[i] as i32;
            i += 1;
        }
        sum
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn silu_same_as_tiny() {
            if !super::available() {
                return;
            }
            let mut v: Vec<f32> = vec![0.0, -0.0, 1.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 87.3, -87.3, 88.7, -88.7, 88.0, 88.4, 88.69, -88.0, -87.29, 1e-30, -1e-30, 126.0, -126.0, 1e30, -1e30];
            // a sweep, and every float bit pattern in a stride
            v.extend((-20000..20000).map(|i| i as f32 * 0.0123));
            v.extend((0..(1u64 << 32)).step_by(4099).map(|b| f32::from_bits(b as u32)));
            let mut w = v.clone();
            super::silu(&mut w);
            for (a, b) in v.iter().zip(&w) {
                let e = distillcw_tiny::silu(*a);
                assert!(e.to_bits() == b.to_bits() || (e.is_nan() && b.is_nan()), "x {a:e}: {e:e} vs {b:e}");
            }
        }

        #[test]
        fn same_sums_as_the_plain_product() {
            if !super::available() {
                eprintln!("skip: no AVX2 (DISTILLCW_SIMD=avx2 under Rosetta 2)");
                return;
            }
            let mut x = 12345u64;
            let mut r = || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x % 255) as i32 - 127) as i8
            };
            for n in [0usize, 1, 15, 16, 17, 31, 32, 33, 48, 63, 64, 120, 128, 240, 480, 481] {
                let a: Vec<i8> = (0..n).map(|_| r()).collect();
                let mut b: Vec<i8> = (0..n).map(|_| r()).collect();
                assert_eq!(super::dot(&a, &b), distillcw_tiny::dot_i8_plain(&a, &b), "n {n}");
                // the extremes
                let a: Vec<i8> = vec![-127; n];
                b.iter_mut().for_each(|v| *v = 127);
                assert_eq!(super::dot(&a, &b), distillcw_tiny::dot_i8_plain(&a, &b), "n {n}, ±127");
                let b: Vec<i8> = vec![-127; n];
                assert_eq!(super::dot(&a, &b), distillcw_tiny::dot_i8_plain(&a, &b), "n {n}, -127");
            }
            for (n, stride) in [(16usize, 16usize), (32, 32), (48, 64), (64, 64), (128, 128), (128, 144)] {
                for nr in 0..10 {
                    let a: Vec<i8> = (0..n).map(|_| r()).collect();
                    let b: Vec<i8> = (0..stride * nr + 16).map(|_| r()).collect();
                    let mut out = vec![0i32; nr];
                    super::rows(&a, &b, stride, &mut out);
                    for (t, o) in out.iter().enumerate() {
                        assert_eq!(*o, distillcw_tiny::dot_i8_plain(&a, &b[t * stride..t * stride + n]), "n {n}, {nr} rows");
                    }
                }
            }
        }
    }
}

/// The same products and SiLU in 128 bits: SSSE3 (`pmaddubsw`, `psignb`), compiled for SSE4.1
/// and SSE4.2 too (the SiLU's selects are SSE4.1's): Goldmont Plus (J4125) and Tremont (N5105,
/// N6005) have them all and no AVX.
#[cfg(target_arch = "x86_64")]
pub mod sse {
    use std::arch::x86_64::*;

    /// SSSE3 and SSE4.1 (with SSE4.2: every Atom without AVX2 that can run the skimmer;
    /// the CPUs with SSSE3 only, the first Atoms and early Core 2, are left to the plain ones).
    pub fn available() -> bool {
        std::is_x86_feature_detected!("ssse3") && std::is_x86_feature_detected!("sse4.1") && std::is_x86_feature_detected!("sse4.2")
    }

    /// `a · b` over `min(a.len(), b.len())`. Installed only once SSSE3 is detected.
    pub fn dot(a: &[i8], b: &[i8]) -> i32 {
        // SAFETY: `install` puts this in place only on a CPU with SSSE3, SSE4.1 and SSE4.2
        unsafe { dot_ssse3(a, b) }
    }

    #[target_feature(enable = "ssse3,sse4.1,sse4.2")]
    unsafe fn dot_ssse3(a: &[i8], b: &[i8]) -> i32 {
        let n = a.len().min(b.len());
        let ones = _mm_set1_epi16(1);
        let mut acc = _mm_setzero_si128();
        let mut i = 0;
        while i + 16 <= n {
            // SAFETY: i + 16 <= n bytes of both
            let va = unsafe { _mm_loadu_si128(a.as_ptr().add(i) as *const __m128i) };
            let vb = unsafe { _mm_loadu_si128(b.as_ptr().add(i) as *const __m128i) };
            let pairs = _mm_maddubs_epi16(_mm_sign_epi8(va, va), _mm_sign_epi8(vb, va));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(pairs, ones));
            i += 16;
        }
        let s = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, 0b01_00_11_10));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
        let mut sum = _mm_cvtsi128_si32(s);
        while i < n {
            sum += a[i] as i32 * b[i] as i32;
            i += 1;
        }
        sum
    }

    /// `out[t] = a · b[t·stride..t·stride + a.len()]` (`DotRows`), four rows at a time.
    pub fn rows(a: &[i8], b: &[i8], stride: usize, out: &mut [i32]) {
        let n = a.len();
        assert!(n % 16 == 0 && (out.is_empty() || b.len() >= (out.len() - 1) * stride + n));
        // SAFETY: SSSE3 as `dot`; every row read lies within b (asserted)
        unsafe { rows_ssse3(a, b, stride, out) }
    }

    #[target_feature(enable = "ssse3,sse4.1,sse4.2")]
    unsafe fn rows_ssse3(a: &[i8], b: &[i8], stride: usize, out: &mut [i32]) {
        let n = a.len();
        let ones = _mm_set1_epi16(1);
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut t = 0;
        while t + 4 <= out.len() {
            let r = [0, 1, 2, 3].map(|k| unsafe { bp.add((t + k) * stride) });
            let mut acc = [_mm_setzero_si128(); 4];
            let mut i = 0;
            while i < n {
                // SAFETY: i + 16 <= n bytes of a and of each row (n a multiple of 16)
                let va = unsafe { _mm_loadu_si128(ap.add(i) as *const __m128i) };
                let ua = _mm_sign_epi8(va, va);
                for k in 0..4 {
                    let vb = unsafe { _mm_loadu_si128(r[k].add(i) as *const __m128i) };
                    let pairs = _mm_maddubs_epi16(ua, _mm_sign_epi8(vb, va));
                    acc[k] = _mm_add_epi32(acc[k], _mm_madd_epi16(pairs, ones));
                }
                i += 16;
            }
            let s = _mm_hadd_epi32(_mm_hadd_epi32(acc[0], acc[1]), _mm_hadd_epi32(acc[2], acc[3]));
            // SAFETY: t + 4 <= out.len()
            unsafe { _mm_storeu_si128(out.as_mut_ptr().add(t) as *mut __m128i, s) };
            t += 4;
        }
        while t < out.len() {
            out[t] = unsafe { dot_ssse3(a, &b[t * stride..t * stride + n]) };
            t += 1;
        }
    }

    /// `v = silu(v)` for every value, four at a time (as `avx2::silu`).
    pub fn silu(v: &mut [f32]) {
        // SAFETY: as `dot`
        unsafe { silu_sse41(v) }
    }

    #[target_feature(enable = "ssse3,sse4.1,sse4.2")]
    unsafe fn silu_sse41(v: &mut [f32]) {
        let n = v.len() / 4 * 4;
        for c in v[..n].chunks_exact_mut(4) {
            // SAFETY: 4 floats
            let x = unsafe { _mm_loadu_ps(c.as_ptr()) };
            let e = exp4(_mm_sub_ps(_mm_setzero_ps(), x));
            let one = _mm_set1_ps(1.0);
            let y = _mm_mul_ps(x, _mm_div_ps(one, _mm_add_ps(one, e)));
            unsafe { _mm_storeu_ps(c.as_mut_ptr(), y) };
        }
        for x in &mut v[n..] {
            *x = distillcw_tiny::silu(*x);
        }
    }

    /// `v = exp(v)` for every value (as `avx2::exp`).
    pub fn exp(v: &mut [f32]) {
        // SAFETY: as `dot`
        unsafe { map4(v, |x| exp4(x), distillcw_tiny::bench_exp) }
    }

    /// `v = sigmoid(v)` for every value (as `avx2::sigmoid`).
    pub fn sigmoid(v: &mut [f32]) {
        // SAFETY: as `dot`
        unsafe {
            map4(
                v,
                |x| {
                    let one = _mm_set1_ps(1.0);
                    _mm_div_ps(one, _mm_add_ps(one, exp4(_mm_sub_ps(_mm_setzero_ps(), x))))
                },
                distillcw_tiny::sigmoid,
            )
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2")]
    unsafe fn map4(v: &mut [f32], f: impl Fn(__m128) -> __m128, tail: fn(f32) -> f32) {
        let n = v.len() / 4 * 4;
        for c in v[..n].chunks_exact_mut(4) {
            // SAFETY: 4 floats
            unsafe { _mm_storeu_ps(c.as_mut_ptr(), f(_mm_loadu_ps(c.as_ptr()))) };
        }
        for x in &mut v[n..] {
            *x = tail(*x);
        }
    }

    /// distillcw-tiny's `ops::exp` in four lanes (as `avx2::exp8`).
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2")]
    fn exp4(x: __m128) -> __m128 {
        const LOG2E: f32 = core::f32::consts::LOG2_E;
        const LN2_HI: f32 = 0.693_145_75;
        const LN2_LO: f32 = 1.428_606_8e-6;
        const C6: f32 = 1.0 / 720.0;
        const C5: f32 = 1.0 / 120.0;
        const C4: f32 = 1.0 / 24.0;
        const C3: f32 = 1.0 / 6.0;
        let set = _mm_set1_ps;
        let y = _mm_mul_ps(x, set(LOG2E));
        let ge = _mm_cmpge_ps(y, _mm_setzero_ps());
        let yr = _mm_blendv_ps(_mm_sub_ps(y, set(0.5)), _mm_add_ps(y, set(0.5)), ge);
        let k = _mm_cvttps_epi32(yr);
        let kf = _mm_cvtepi32_ps(k);
        let r = _mm_sub_ps(_mm_sub_ps(x, _mm_mul_ps(kf, set(LN2_HI))), _mm_mul_ps(kf, set(LN2_LO)));
        let mut p = _mm_add_ps(set(C5), _mm_mul_ps(r, set(C6)));
        p = _mm_add_ps(set(C4), _mm_mul_ps(r, p));
        p = _mm_add_ps(set(C3), _mm_mul_ps(r, p));
        p = _mm_add_ps(set(0.5), _mm_mul_ps(r, p));
        p = _mm_add_ps(set(1.0), _mm_mul_ps(r, p));
        p = _mm_add_ps(set(1.0), _mm_mul_ps(r, p));
        let e127 = _mm_set1_epi32(127);
        let lo = _mm_mul_ps(p, _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(k, e127), 23)));
        let hi = _mm_mul_ps(_mm_mul_ps(p, _mm_castsi128_ps(_mm_set1_epi32(254 << 23))), _mm_castsi128_ps(_mm_slli_epi32(k, 23)));
        let big = _mm_castsi128_ps(_mm_cmpgt_epi32(k, e127));
        let mut res = _mm_blendv_ps(lo, hi, big);
        res = _mm_blendv_ps(res, x, _mm_cmpunord_ps(x, x));
        res = _mm_blendv_ps(res, set(f32::INFINITY), _mm_cmpgt_ps(x, set(88.7)));
        _mm_blendv_ps(res, _mm_setzero_ps(), _mm_cmplt_ps(x, set(-87.3)))
    }

    #[cfg(test)]
    mod tests {
        fn rng() -> impl FnMut() -> i8 {
            let mut x = 12345u64;
            move || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x % 255) as i32 - 127) as i8
            }
        }

        #[test]
        fn same_sums_as_the_plain_product() {
            if !super::available() {
                return;
            }
            let mut r = rng();
            for n in [0usize, 1, 15, 16, 17, 31, 32, 33, 48, 63, 64, 120, 128, 240, 480, 481] {
                let a: Vec<i8> = (0..n).map(|_| r()).collect();
                let b: Vec<i8> = (0..n).map(|_| r()).collect();
                assert_eq!(super::dot(&a, &b), distillcw_tiny::dot_i8_plain(&a, &b), "n {n}");
                let a: Vec<i8> = vec![-127; n];
                let b: Vec<i8> = vec![127; n];
                assert_eq!(super::dot(&a, &b), distillcw_tiny::dot_i8_plain(&a, &b), "n {n}, ±127");
                let b: Vec<i8> = vec![-127; n];
                assert_eq!(super::dot(&a, &b), distillcw_tiny::dot_i8_plain(&a, &b), "n {n}, -127");
            }
            for (n, stride) in [(16usize, 16usize), (32, 32), (48, 64), (64, 64), (128, 128), (128, 144)] {
                for nr in 0..10 {
                    let a: Vec<i8> = (0..n).map(|_| r()).collect();
                    let b: Vec<i8> = (0..stride * nr + 16).map(|_| r()).collect();
                    let mut out = vec![0i32; nr];
                    super::rows(&a, &b, stride, &mut out);
                    for (t, o) in out.iter().enumerate() {
                        assert_eq!(*o, distillcw_tiny::dot_i8_plain(&a, &b[t * stride..t * stride + n]), "n {n}, {nr} rows");
                    }
                }
            }
        }

        #[test]
        fn silu_same_as_tiny() {
            if !super::available() {
                return;
            }
            let mut v: Vec<f32> = vec![0.0, -0.0, 1.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 87.3, -87.3, 88.7, -88.7, 88.4, 88.69, -87.29, 1e-30, 1e30, -1e30];
            v.extend((-20000..20000).map(|i| i as f32 * 0.0123));
            v.extend((0..(1u64 << 32)).step_by(4099).map(|b| f32::from_bits(b as u32)));
            let mut w = v.clone();
            super::silu(&mut w);
            for (a, b) in v.iter().zip(&w) {
                let e = distillcw_tiny::silu(*a);
                assert!(e.to_bits() == b.to_bits() || (e.is_nan() && b.is_nan()), "x {a:e}: {e:e} vs {b:e}");
            }
        }
    }
}

/// The products in AVX-VNNI (Gracemont: the N100; Alder Lake and later): `vpdpbusd` sums four
/// unsigned × signed byte products into each 32-bit lane in one instruction, without the 16-bit
/// step, on the same |a| and a's sign moved onto b: the same sums. Not run on the machine it was
/// written on (a Zen 2): the start-up check guards it.
#[cfg(target_arch = "x86_64")]
pub mod vnni {
    use std::arch::x86_64::*;

    pub fn available() -> bool {
        std::is_x86_feature_detected!("avxvnni") && std::is_x86_feature_detected!("avx2")
    }

    pub fn dot(a: &[i8], b: &[i8]) -> i32 {
        // SAFETY: `install` puts this in place only on a CPU with AVX-VNNI and AVX2
        unsafe { dot_vnni(a, b) }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn dot_vnni(a: &[i8], b: &[i8]) -> i32 {
        let n = a.len().min(b.len());
        let mut acc = _mm256_setzero_si256();
        let mut i = 0;
        while i + 32 <= n {
            // SAFETY: i + 32 <= n bytes of both
            let va = unsafe { _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i) };
            let vb = unsafe { _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i) };
            acc = _mm256_dpbusd_avx_epi32(acc, _mm256_sign_epi8(va, va), _mm256_sign_epi8(vb, va));
            i += 32;
        }
        let mut s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        if i + 16 <= n {
            // SAFETY: i + 16 <= n
            let va = unsafe { _mm_loadu_si128(a.as_ptr().add(i) as *const __m128i) };
            let vb = unsafe { _mm_loadu_si128(b.as_ptr().add(i) as *const __m128i) };
            s = _mm_dpbusd_avx_epi32(s, _mm_sign_epi8(va, va), _mm_sign_epi8(vb, va));
            i += 16;
        }
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
        let mut sum = _mm_cvtsi128_si32(s);
        while i < n {
            sum += a[i] as i32 * b[i] as i32;
            i += 1;
        }
        sum
    }

    /// `DotRows`, four rows at a time (as `avx2::rows`).
    pub fn rows(a: &[i8], b: &[i8], stride: usize, out: &mut [i32]) {
        let n = a.len();
        assert!(n % 16 == 0 && (out.is_empty() || b.len() >= (out.len() - 1) * stride + n));
        // SAFETY: as `dot`; every row read lies within b (asserted)
        unsafe { rows_vnni(a, b, stride, out) }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn rows_vnni(a: &[i8], b: &[i8], stride: usize, out: &mut [i32]) {
        let n = a.len();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut t = 0;
        while t + 4 <= out.len() {
            let r = [0, 1, 2, 3].map(|k| unsafe { bp.add((t + k) * stride) });
            let mut acc = [_mm256_setzero_si256(); 4];
            let mut i = 0;
            while i + 32 <= n {
                // SAFETY: i + 32 <= n bytes of a and of each row
                let va = unsafe { _mm256_loadu_si256(ap.add(i) as *const __m256i) };
                let ua = _mm256_sign_epi8(va, va);
                for k in 0..4 {
                    let vb = unsafe { _mm256_loadu_si256(r[k].add(i) as *const __m256i) };
                    acc[k] = _mm256_dpbusd_avx_epi32(acc[k], ua, _mm256_sign_epi8(vb, va));
                }
                i += 32;
            }
            let h = |v: __m256i| _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            let mut q = [h(acc[0]), h(acc[1]), h(acc[2]), h(acc[3])];
            if i < n {
                // the last 16 (n is a multiple of 16)
                let va = unsafe { _mm_loadu_si128(ap.add(i) as *const __m128i) };
                let ua = _mm_sign_epi8(va, va);
                for k in 0..4 {
                    let vb = unsafe { _mm_loadu_si128(r[k].add(i) as *const __m128i) };
                    q[k] = _mm_dpbusd_avx_epi32(q[k], ua, _mm_sign_epi8(vb, va));
                }
            }
            let s = _mm_hadd_epi32(_mm_hadd_epi32(q[0], q[1]), _mm_hadd_epi32(q[2], q[3]));
            // SAFETY: t + 4 <= out.len()
            unsafe { _mm_storeu_si128(out.as_mut_ptr().add(t) as *mut __m128i, s) };
            t += 4;
        }
        while t < out.len() {
            out[t] = unsafe { dot_vnni(a, &b[t * stride..t * stride + n]) };
            t += 1;
        }
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn same_as_plain() {
            if !super::available() {
                eprintln!("skip: no AVX-VNNI");
                return;
            }
            let k = super::super::Kit { name: "AVX-VNNI", dot: super::dot, rows: super::rows, silu: None, exp_sig: None };
            assert!(super::super::checks(&k));
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_chosen_kit_checks() {
        // the CPU's own choice passes its check (whatever it is)
        assert!(["AVX-VNNI", "AVX2", "SSSE3", "plain"].contains(&super::name()));
        for k in super::candidates() {
            assert!(super::checks(&k), "{}", k.name);
        }
    }

    #[test]
    fn exp_and_sigmoid_same_as_tiny_everywhere() {
        let mut v: Vec<f32> = (-20000..20000).map(|i| i as f32 * 0.0123).collect();
        v.extend((0..(1u64 << 32)).step_by(4099).map(|b| f32::from_bits(b as u32)));
        v.extend([f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, 87.3, -87.3, 88.7, -88.7]);
        for k in super::candidates() {
            let Some((e, sg)) = k.exp_sig else { continue };
            for (f, g, what) in [(e, distillcw_tiny::bench_exp as fn(f32) -> f32, "exp"), (sg, distillcw_tiny::sigmoid, "sigmoid")] {
                let mut w = v.clone();
                f(&mut w);
                for (a, b) in v.iter().zip(&w) {
                    let r = g(*a);
                    assert!(r.to_bits() == b.to_bits() || (r.is_nan() && b.is_nan()), "{} {what}({a:e}): {r:e} vs {b:e}", k.name);
                }
            }
        }
    }
}

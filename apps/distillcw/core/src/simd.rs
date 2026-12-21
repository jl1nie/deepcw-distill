//! The int8 dot products of distillcw-tiny in AVX2, installed at run time on an x86-64 CPU that
//! has it (`set_dot_i8`, `set_dot_i8_rows`; the CoreS3 installs its own the same way). The
//! release is built for plain x86-64, where the compiler may use SSE2 only.
//!
//! Each pair of int8 products goes through `vpmaddubsw` (unsigned × signed, summed in 16 bits):
//! `a` is made unsigned as |a| and its sign moved onto `b` (`vpsignb`). The model's int8 values
//! lie in -127..=127 (`quantize_row`, and the weights alike), so a pair sums to at most 2·127² =
//! 32 258 and never saturates: the sums are exactly the plain product's.
//! `DISTILLCW_SIMD=off` leaves the plain products in place; `DISTILLCW_SIMD=avx2` installs AVX2
//! without asking the CPU (Rosetta 2 runs AVX2 but does not report it; elsewhere a CPU without
//! it stops on the first product).

/// Install the fastest products this CPU has; once per process, before the model runs.
pub fn install() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var("DISTILLCW_SIMD").is_ok_and(|v| v == "off") {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if avx2::available() {
            distillcw_tiny::set_dot_i8(avx2::dot);
            distillcw_tiny::set_dot_i8_rows(avx2::rows);
        }
    });
}

/// Which products are in use, for the program's start-up line.
pub fn name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    if avx2::available() && !std::env::var("DISTILLCW_SIMD").is_ok_and(|v| v == "off") {
        return "AVX2";
    }
    "plain"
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

    /// `out[t] = a · b[t·stride..t·stride + a.len()]` (distillcw-tiny's `DotRows`).
    pub fn rows(a: &[i8], b: &[i8], stride: usize, out: &mut [i32]) {
        let n = a.len();
        for (t, o) in out.iter_mut().enumerate() {
            // SAFETY: as `dot`
            *o = unsafe { dot_avx2(a, &b[t * stride..t * stride + n]) };
        }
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
            let a: Vec<i8> = (0..64).map(|_| r()).collect();
            let b: Vec<i8> = (0..64 * 5 + 16).map(|_| r()).collect();
            let mut out = [0i32; 5];
            super::rows(&a, &b, 64, &mut out);
            for (t, o) in out.iter().enumerate() {
                assert_eq!(*o, distillcw_tiny::dot_i8_plain(&a, &b[t * 64..t * 64 + 64]));
            }
        }
    }
}

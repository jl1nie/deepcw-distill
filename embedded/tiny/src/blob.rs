//! The `.dcwt` model blob (written by `scripts/export_tiny.py`): a configuration, then named
//! float32 tensors read in place. The bytes must start on a 16-byte boundary (see
//! [`Aligned`] for `include_bytes!`); each tensor starts on one too, so SIMD dot products can
//! read its rows in place.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

/// Model configuration, in the blob's order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub freq_bins: usize,
    pub num_classes: usize,
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub ffn_mult: usize,
    pub conv_kernel: usize,
    /// encoder frames per chunk
    pub chunk: usize,
    pub left_chunks: usize,
    pub lookahead_chunks: usize,
    pub frontend: [usize; 3],
    /// 0: self-attention; else the attention-free token mixer, a second conv module with this
    /// causal kernel (the top layer's also sees `lookahead_chunks·chunk` frames ahead)
    pub mixer_kernel: usize,
}

impl Config {
    /// How far back (s) an output can depend on: every layer adds its attention's past
    /// (own chunk + left chunks; the conv mixer's kernel instead) and its depthwise conv.
    /// Longer than the 12 s training clips, the model needs the idle reset (training.md, 3).
    pub fn stacked_context_s(&self) -> f64 {
        let mix = if self.mixer_kernel > 0 { self.mixer_kernel - 1 } else { (self.left_chunks + 1) * self.chunk };
        (self.num_layers * (mix + self.conv_kernel - 1)) as f64 * 0.03
    }

    /// The idle reset this model needs: 4 s if its stacked context outlives the training clips.
    pub fn idle_reset_s(&self) -> Option<f64> {
        (self.stacked_context_s() > 12.0).then_some(4.0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Tensor<'a> {
    pub shape: [usize; 4],
    pub ndim: usize,
    pub data: &'a [f32],
}

pub struct Blob<'a> {
    pub config: Config,
    pub tensors: BTreeMap<&'a str, Tensor<'a>>,
}

/// Wraps `include_bytes!` so the blob starts on a 16-byte boundary:
/// `static B: &Aligned<[u8]> = &Aligned(*include_bytes!("m.dcwt"));`
#[repr(C, align(16))]
pub struct Aligned<T: ?Sized>(pub T);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    BadMagic,
    BadVersion,
    Truncated,
    Misaligned,
    Missing,
    Shape,
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let s = self.b.get(self.p..self.p + n).ok_or(Error::Truncated)?;
        self.p += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u16(&mut self) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
}

impl<'a> Blob<'a> {
    pub fn parse(b: &'a [u8]) -> Result<Self, Error> {
        if !(b.as_ptr() as usize).is_multiple_of(16) {
            return Err(Error::Misaligned);
        }
        let mut r = Reader { b, p: 0 };
        if r.take(4)? != b"DCWT" {
            return Err(Error::BadMagic);
        }
        let align = match r.u32()? {
            1 => 4,
            2 => 16,
            _ => return Err(Error::BadVersion),
        };
        let n = r.u32()? as usize;
        let mut c = Vec::with_capacity(n);
        for _ in 0..n {
            c.push(r.u32()? as usize);
        }
        if c.len() < 13 {
            return Err(Error::Truncated);
        }
        let config = Config {
            freq_bins: c[0],
            num_classes: c[1],
            d_model: c[2],
            num_layers: c[3],
            num_heads: c[4],
            ffn_mult: c[5],
            conv_kernel: c[6],
            chunk: c[7],
            left_chunks: c[8],
            lookahead_chunks: c[9],
            frontend: [c[10], c[11], c[12]],
            mixer_kernel: c.get(13).copied().unwrap_or(0),
        };
        let count = r.u32()? as usize;
        let mut tensors = BTreeMap::new();
        for _ in 0..count {
            let nl = r.u16()? as usize;
            let name = core::str::from_utf8(r.take(nl)?).map_err(|_| Error::Truncated)?;
            let ndim = r.take(1)?[0] as usize;
            if ndim > 4 {
                return Err(Error::Shape);
            }
            let mut shape = [1usize; 4];
            for s in shape.iter_mut().take(ndim) {
                *s = r.u32()? as usize;
            }
            r.p += (align - r.p % align) % align;
            let len: usize = shape[..ndim].iter().product();
            let bytes = r.take(len * 4)?;
            // SAFETY: the blob starts 16-aligned (checked) and every tensor is padded to a
            // 4- or 16-byte offset, so `bytes` is f32-aligned; little-endian targets only.
            let data = unsafe { core::slice::from_raw_parts(bytes.as_ptr() as *const f32, len) };
            tensors.insert(name, Tensor { shape, ndim, data });
        }
        Ok(Self { config, tensors })
    }

    /// The tensor `name`, checked to hold `len` values.
    pub fn get(&self, name: &str, len: usize) -> Result<&'a [f32], Error> {
        let t = self.tensors.get(name).ok_or(Error::Missing)?;
        if t.data.len() != len {
            return Err(Error::Shape);
        }
        Ok(t.data)
    }
}

#[cfg(target_endian = "big")]
compile_error!("distillcw-tiny reads the blob's float32 in place: little-endian targets only");

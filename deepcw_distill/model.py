"""Conformer-CTC model with the same layout as DeepCW's model.onnx.

The teacher (d_model=192, 6 layers, 6 heads, conv kernel 17, frontend 32/64/96)
can be rebuilt with ``ModelConfig.teacher()`` and loaded from the ONNX file
(see teacher.py). Students use the same class with smaller settings, so the
input/output contract stays identical:

    input  spectrogram [B, 1, T, 65]  (noise_q90_log1p normalised)
    output log_probs   [B, (T-1)//2+1, 42]  (blank = 41)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import os

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    freq_bins: int = 65
    num_classes: int = 42
    frontend_channels: tuple[int, ...] = (32, 64, 96)
    frontend_groups: int = 8
    d_model: int = 192
    num_layers: int = 6
    num_heads: int = 6
    ffn_mult: int = 2
    conv_kernel: int = 17
    # "none" matches the exported teacher (BN was likely folded into the
    # depthwise conv at export). Students train better with a real norm.
    conv_norm: str = "batch"
    dropout: float = 0.1
    # Local attention (frames at the output rate, 30 ms each). None = full.
    attn_left: int | None = None
    attn_right: int | None = None
    # Fake-quantise frontend activations like the teacher's QDQ nodes.
    frontend_act_scales: tuple[float, ...] | None = None
    # Low-rank factorisation of every encoder projection (FFN, attention,
    # conv-module pointwise): W [out,in] ~= B [out,r] @ A [r,in]. None = full rank.
    rank: int | None = None
    # --- streaming (see streaming.py) ---
    # causal: frontend convs see only past frames, depthwise conv is causal.
    causal: bool = False
    # "group" (teacher) normalises over time; "batch" is per-frame at inference.
    frontend_norm: str = "group"
    # "abs" sinusoidal (teacher) or "rope" (relative, streaming-friendly).
    pos: str = "abs"
    # Chunked attention: a frame attends to its own chunk (all of it) and the
    # previous left_chunks chunks. Frames are 30 ms at the encoder rate.
    chunk: int | None = None
    left_chunks: int = 10
    # Look-ahead for chunked students: the *last* encoder layer may also attend to the next
    # `lookahead_chunks` chunks. Only one layer may look ahead, otherwise the look-ahead
    # compounds with depth; so the latency grows by exactly lookahead_chunks * chunk frames.
    lookahead_chunks: int = 0
    # Token mixer of each block: "attn" (self-attention) or "conv": a second conv module in its
    # place (causal depthwise kernel mixer_kernel; the top layer also sees lookahead_chunks *
    # chunk frames ahead, as the look-ahead attention does). The attention-free ablation.
    mixer: str = "attn"
    mixer_kernel: int = 48

    @staticmethod
    def teacher() -> "ModelConfig":
        return ModelConfig(conv_norm="none", dropout=0.0)

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, dict] = {
    # name: overrides on ModelConfig
    "s128x6": dict(d_model=128, num_layers=6, num_heads=4, frontend_channels=(24, 48, 64), conv_kernel=17),
    "s128x4": dict(d_model=128, num_layers=4, num_heads=4, frontend_channels=(24, 48, 64), conv_kernel=17),
    "s96x6": dict(d_model=96, num_layers=6, num_heads=4, frontend_channels=(16, 32, 48), conv_kernel=17),
    "s64x6": dict(d_model=64, num_layers=6, num_heads=4, frontend_channels=(16, 32, 32), conv_kernel=15),
    # Streaming students: causal frontend/convs, RoPE, chunk 16 (0.48 s), 10 past chunks (4.8 s).
    "st128": dict(d_model=128, num_layers=6, num_heads=4, frontend_channels=(24, 48, 64), conv_kernel=15,
                  causal=True, frontend_norm="batch", pos="rope", chunk=16, left_chunks=10),
    "st96": dict(d_model=96, num_layers=6, num_heads=4, frontend_channels=(16, 32, 48), conv_kernel=15,
                 causal=True, frontend_norm="batch", pos="rope", chunk=16, left_chunks=10),
    # st96 whose top layer also sees the next chunk: +0.48 s latency (about 1 s in all)
    # wider and shallower: about the same weights, 17% less streaming state (ESP32's SRAM)
    "st120la": dict(d_model=120, num_layers=4, num_heads=4, frontend_channels=(16, 32, 48), conv_kernel=15,
                    causal=True, frontend_norm="batch", pos="rope", chunk=16, left_chunks=10, lookahead_chunks=1),
    "st96la": dict(d_model=96, num_layers=6, num_heads=4, frontend_channels=(16, 32, 48), conv_kernel=15,
                   causal=True, frontend_norm="batch", pos="rope", chunk=16, left_chunks=10, lookahead_chunks=1),
    # the fixed station's (a PC: the skimmer app): st128 with the look-ahead, about twice st120la
    "st128la": dict(d_model=128, num_layers=6, num_heads=4, frontend_channels=(24, 48, 64), conv_kernel=15,
                    causal=True, frontend_norm="batch", pos="rope", chunk=16, left_chunks=10, lookahead_chunks=1),
    # the S3 model's layout (st120la, 2 past chunks: stacked context 7.4 s) at width 96: linear
    # layers, most of the CoreS3's time, about 36% cheaper
    "st96x4": dict(d_model=96, num_layers=4, num_heads=4, frontend_channels=(16, 32, 48), conv_kernel=15,
                   causal=True, frontend_norm="batch", pos="rope", chunk=16, left_chunks=2, lookahead_chunks=1),
    # the attention-free ablation of st120la with left_chunks=2: same span per layer (48 frames back)
    "st120c": dict(d_model=120, num_layers=4, num_heads=4, frontend_channels=(16, 32, 48), conv_kernel=15,
                   causal=True, frontend_norm="batch", pos="rope", chunk=16, left_chunks=2, lookahead_chunks=1,
                   mixer="conv", mixer_kernel=48),
}


def make_config(preset: str, **overrides) -> ModelConfig:
    if preset == "teacher":
        cfg = ModelConfig.teacher()
    elif preset.startswith("svd"):
        # Teacher layout with every encoder projection factorised to rank r,
        # initialised from the teacher by SVD (see svd_init.py).
        cfg = ModelConfig.teacher()
        cfg.rank = int(preset[3:])
        cfg.dropout = 0.05
    else:
        cfg = ModelConfig(**PRESETS[preset])
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    return cfg


class LowRankLinear(nn.Module):
    def __init__(self, d_in: int, d_out: int, rank: int, bias: bool = True):
        super().__init__()
        self.A = nn.Linear(d_in, rank, bias=False)
        self.B = nn.Linear(rank, d_out, bias=bias)

    def forward(self, x):
        return self.B(self.A(x))


def make_proj(d_in: int, d_out: int, rank: int | None, bias: bool = True) -> nn.Module:
    if rank is None or rank * (d_in + d_out) >= d_in * d_out:
        # dense when factorising would not save parameters
        return nn.Linear(d_in, d_out, bias=bias)
    return LowRankLinear(d_in, d_out, rank, bias)


def _fake_quant(x: torch.Tensor, scale: float) -> torch.Tensor:
    # The teacher's activation QDQ uses uint8 with zero point 0, i.e. [0, 255*scale].
    return torch.clamp(torch.round(x / scale), 0, 255) * scale


# Faster training on ROCm (docs/en/rocm_speed_plan.md). MIOpen runs the frontend's small
# Conv2d weight gradients and the depthwise Conv1d on slow kernels; both are rewritten for
# compiled training only. Off by default: in the S3 recipe it gave no speed-up (14.2 against
# 14.3 it/s, 2026-12-17). DEEPCW_FAST_CONV=1 turns it on; read once at import. The gate also
# needs torch.compile to be tracing (so eager runs, evaluations and ONNX export with
# dynamo=False keep the plain convs), grad mode and a GPU input.
_FAST_CONV = os.environ.get("DEEPCW_FAST_CONV", "0") == "1"
_SHIFT_SUM_MAX_TAPS = 17   # the depthwise convs (15, 17); not st120c's conv mixer (48-64 taps)


def _fast_conv(x: torch.Tensor) -> bool:
    # Not without grad (the teacher under no_grad): nothing then saves the GLU's output, so
    # Inductor recomputes it inside every tap of the shift-sum, and the AMD LLVM backend took
    # over 10 minutes on one such kernel (5 MB of IR) for the teacher's k17.
    return _FAST_CONV and x.is_cuda and torch.is_grad_enabled() and torch.compiler.is_compiling()


def _conv_taps(x: torch.Tensor, kh: int, kw: int, sh: int, sw: int, ho: int, wo: int) -> torch.Tensor:
    """[B, C, H, W] (already padded) -> [B, C, kh*kw, ho, wo]: the input under each tap."""
    return torch.stack([x[:, :, i:i + sh * (ho - 1) + 1:sh, j:j + sw * (wo - 1) + 1:sw]
                        for i in range(kh) for j in range(kw)], 2)


class _Conv2dGemmWGrad(torch.autograd.Function):
    """A bias-free Conv2d whose weight gradient is one GEMM over (batch, positions), instead
    of MIOpen's per-clip kernels. Forward and input gradient are the plain convolution, so
    the output equals F.conv2d's to the bit. x and w arrive already cast to the compute dtype
    (the caller does autocast's cast itself), and those cast tensors are what is saved."""

    @staticmethod
    def forward(ctx, x, w, stride, padding, w_dtype):
        ctx.save_for_backward(x, w)
        ctx.stride, ctx.padding, ctx.w_dtype = stride, padding, w_dtype
        return F.conv2d(x, w, None, stride, padding)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        g = g.to(x.dtype)
        gx = gw = None
        if ctx.needs_input_grad[0]:
            gx = torch.nn.grad.conv2d_input(x.shape, w, g, ctx.stride, ctx.padding)
        if ctx.needs_input_grad[1]:
            (sh, sw), (ph, pw) = ctx.stride, ctx.padding
            o, c, kh, kw = w.shape
            xp = F.pad(x, (pw, pw, ph, ph)) if (ph or pw) else x
            b, _, ho, wo = g.shape
            p = _conv_taps(xp, kh, kw, sh, sw, ho, wo)                    # [B, C, k, Ho, Wo]
            p = p.permute(1, 2, 0, 3, 4).reshape(c * kh * kw, b * ho * wo)  # [C*k, B*Ho*Wo]
            gm = g.permute(1, 0, 2, 3).reshape(o, b * ho * wo)              # [O, B*Ho*Wo]
            gw = torch.mm(gm, p.t()).reshape(o, c, kh, kw).to(ctx.w_dtype)
        return gx, gw, None, None, None


def _conv2d_fast(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    w = conv.weight
    if torch.is_autocast_enabled(x.device.type):
        dt = torch.get_autocast_dtype(x.device.type)
        x, wc = x.to(dt), w.to(dt)
    else:
        wc = w.to(x.dtype)
    return _Conv2dGemmWGrad.apply(x, wc, conv.stride, conv.padding, w.dtype)


class Frontend(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        chans = (1,) + tuple(cfg.frontend_channels)
        strides = [(2, 2)] + [(1, 2)] * (len(cfg.frontend_channels) - 1)
        self.causal = cfg.causal
        # causal: pad time on the left only (2 past frames), frequency on both sides
        self.convs = nn.ModuleList(
            nn.Conv2d(chans[i], chans[i + 1], 3, stride=strides[i], padding=0 if cfg.causal else 1, bias=False)
            for i in range(len(cfg.frontend_channels))
        )
        if cfg.frontend_norm == "batch":
            self.norms = nn.ModuleList(nn.BatchNorm2d(c) for c in cfg.frontend_channels)
        else:
            self.norms = nn.ModuleList(nn.GroupNorm(cfg.frontend_groups, c) for c in cfg.frontend_channels)
        self.act_scales = cfg.frontend_act_scales
        f = cfg.freq_bins
        for _ in cfg.frontend_channels:
            f = (f - 1) // 2 + 1
        self.out_freq = f
        self.out_dim = cfg.frontend_channels[-1] * f

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B,1,T,F] -> [B,T',C*F']
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if self.act_scales is not None:
                x = _fake_quant(x, self.act_scales[i])
            if self.causal:
                x = F.pad(x, (1, 1, 2, 0))
            x = F.relu(norm(_conv2d_fast(conv, x) if _fast_conv(x) else conv(x)))
        b, c, t, f = x.shape
        return x.permute(0, 2, 1, 3).reshape(b, t, c * f)


def sinusoidal_pe(length: int, dim: int, device, dtype) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    freq = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe.to(dtype)


def rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Rotary position embedding. x [B,H,T,dh], pos [T] (float, may be negative)."""
    dh = x.shape[-1]
    half = dh // 2
    freq = torch.exp(torch.arange(half, device=x.device, dtype=torch.float32) * (-math.log(10000.0) / half))
    ang = pos.float()[:, None] * freq[None, :]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:2 * half]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if dh % 2:
        out = torch.cat([out, x[..., -1:]], dim=-1)
    return out


class FeedForward(nn.Module):
    def __init__(self, d: int, mult: int, dropout: float, rank: int | None = None):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.linear1 = make_proj(d, d * mult, rank)
        self.linear2 = make_proj(d * mult, d, rank)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.linear2(self.dropout(F.silu(self.linear1(self.norm(x))))))


def _depthwise_shift_sum(conv: nn.Conv1d, y: torch.Tensor) -> torch.Tensor:
    """The depthwise Conv1d written as a sum of shifted slices: same parameters and maths, in
    y's dtype (weight and bias are cast to it, as autocast casts them for the Conv1d; added in
    fp32 the bias would promote the result to fp32). Under torch.compile it fuses into one
    kernel, much faster than MIOpen's depthwise conv on ROCm. Used only under _fast_conv's
    gate (compiled training and the compiled teacher); eager, eval and export use the Conv1d."""
    k, pad = conv.kernel_size[0], conv.padding[0]
    if pad:
        y = F.pad(y, (pad, pad))
    t = y.shape[-1] - k + 1
    w = conv.weight[:, 0, :].to(y.dtype)
    out = y[..., 0:t] * w[None, :, 0:1]
    for j in range(1, k):
        out = out + y[..., j:j + t] * w[None, :, j:j + 1]
    if conv.bias is not None:
        out = out + conv.bias.to(y.dtype)[None, :, None]
    return out


class ConvModule(nn.Module):
    def __init__(self, d: int, kernel: int, norm: str, dropout: float, rank: int | None = None,
                 causal: bool = False, right: int = 0):
        super().__init__()
        self.causal = causal
        self.kernel = kernel
        self.right = right  # causal only: frames ahead (the kernel spans kernel-1-right back)
        self.norm = nn.LayerNorm(d)
        # 1x1 convolutions written as Linear on [B,T,D] (same maths as Conv1d k=1)
        self.pointwise_in = make_proj(d, 2 * d, rank)
        self.depthwise = nn.Conv1d(d, d, kernel, padding=0 if causal else kernel // 2, groups=d)
        if norm == "batch":
            self.dw_norm = nn.BatchNorm1d(d)
        elif norm == "layer":
            self.dw_norm = nn.GroupNorm(1, d)
        else:
            self.dw_norm = nn.Identity()
        self.pointwise_out = make_proj(d, d, rank)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):  # [B,T,D]
        y = F.glu(self.pointwise_in(self.norm(x)), dim=-1).transpose(1, 2)
        if self.causal:
            y = F.pad(y, (self.kernel - 1 - self.right, self.right))
        if self.kernel <= _SHIFT_SUM_MAX_TAPS and _fast_conv(y):
            if torch.is_autocast_enabled(y.device.type):
                y = y.to(torch.get_autocast_dtype(y.device.type))
            dw = _depthwise_shift_sum(self.depthwise, y)
        else:
            dw = self.depthwise(y)
        y = F.silu(self.dw_norm(dw)).transpose(1, 2)
        return self.dropout(self.pointwise_out(y))


class SelfAttention(nn.Module):
    """Same parameter names as nn.MultiheadAttention (in_proj_*, out_proj) but
    written with reshape(-1) so ONNX export keeps the time axis dynamic."""

    def __init__(self, d: int, heads: int, dropout: float, rank: int | None = None):
        super().__init__()
        self.heads = heads
        if rank is None:
            self.in_proj_weight = nn.Parameter(torch.empty(3 * d, d))
            self.in_proj_bias = nn.Parameter(torch.zeros(3 * d))
            nn.init.xavier_uniform_(self.in_proj_weight)
            self.in_proj = None
        else:
            self.in_proj = make_proj(d, 3 * d, rank)
        self.out_proj = make_proj(d, d, rank)
        self.dropout = dropout

    def qkv(self, x):
        b, t, d = x.shape
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias) if self.in_proj is None else self.in_proj(x)
        qkv = qkv.reshape(b, -1, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        return qkv[0], qkv[1], qkv[2]

    def forward(self, x, attn_mask=None, pos=None):  # x [B,T,D]; attn_mask bool, True = masked
        b, t, d = x.shape
        q, k, v = self.qkv(x)
        if pos is not None:
            q, k = rope(q, pos), rope(k, pos)
        mask = None if attn_mask is None else ~attn_mask
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).reshape(b, -1, d)
        return self.out_proj(y)


class ConformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, top: bool = False):
        super().__init__()
        d = cfg.d_model
        self.ffn1 = FeedForward(d, cfg.ffn_mult, cfg.dropout, cfg.rank)
        if cfg.mixer == "conv":
            right = cfg.lookahead_chunks * cfg.chunk if (top and cfg.lookahead_chunks) else 0
            self.mix = ConvModule(d, cfg.mixer_kernel + right, cfg.conv_norm, cfg.dropout, cfg.rank, True, right)
        else:
            self.attn_norm = nn.LayerNorm(d)
            self.self_attn = SelfAttention(d, cfg.num_heads, cfg.dropout, cfg.rank)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.conv_module = ConvModule(d, cfg.conv_kernel, cfg.conv_norm, cfg.dropout, cfg.rank, cfg.causal)
        self.ffn2 = FeedForward(d, cfg.ffn_mult, cfg.dropout, cfg.rank)
        self.final_norm = nn.LayerNorm(d)

    def forward(self, x, attn_mask=None, pos=None):
        x = x + 0.5 * self.ffn1(x)
        if hasattr(self, "mix"):
            x = x + self.mix(x)
        else:
            y = self.attn_norm(x)
            y = self.self_attn(y, attn_mask, pos)
            x = x + self.attn_dropout(y)
        x = x + self.conv_module(x)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)


def local_attention_mask(t: int, left: int | None, right: int | None, device) -> torch.Tensor | None:
    if left is None and right is None:
        return None
    i = torch.arange(t, device=device)
    rel = i[None, :] - i[:, None]  # key - query
    allowed = torch.ones(t, t, dtype=torch.bool, device=device)
    if left is not None:
        allowed = allowed & (rel >= -left)
    if right is not None:
        allowed = allowed & (rel <= right)
    return ~allowed  # True = masked


def chunk_attention_mask(t: int, chunk: int, left_chunks: int, device, right_chunks: int = 0) -> torch.Tensor:
    c = torch.arange(t, device=device) // chunk
    rel = c[None, :] - c[:, None]  # key chunk - query chunk
    allowed = (rel <= right_chunks) & (rel >= -left_chunks)
    return ~allowed


class ConformerCTC(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.frontend = Frontend(cfg)
        self.input_projection = nn.Linear(self.frontend.out_dim, cfg.d_model)
        self.input_norm = nn.LayerNorm(cfg.d_model)
        self.input_dropout = nn.Dropout(cfg.dropout)
        self.encoder = nn.ModuleList(ConformerBlock(cfg, j == cfg.num_layers - 1) for j in range(cfg.num_layers))
        self.output_norm = nn.LayerNorm(cfg.d_model)
        self.classifier = nn.Linear(cfg.d_model, cfg.num_classes)

    def forward(self, spectrogram: torch.Tensor, return_hidden: bool = False):
        x = self.frontend(spectrogram)
        x = self.input_norm(self.input_projection(x))
        pos = None
        if self.cfg.pos == "rope":
            pos = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)
        else:
            x = x + sinusoidal_pe(x.shape[1], x.shape[2], x.device, x.dtype).unsqueeze(0)
        x = self.input_dropout(x)
        last_mask = None
        if self.cfg.chunk is not None:
            mask = chunk_attention_mask(x.shape[1], self.cfg.chunk, self.cfg.left_chunks, x.device)
            if self.cfg.lookahead_chunks:
                last_mask = chunk_attention_mask(x.shape[1], self.cfg.chunk, self.cfg.left_chunks, x.device,
                                                 self.cfg.lookahead_chunks)
        else:
            mask = local_attention_mask(x.shape[1], self.cfg.attn_left, self.cfg.attn_right, x.device)
        hidden = []
        for j, blk in enumerate(self.encoder):
            x = blk(x, last_mask if (last_mask is not None and j == len(self.encoder) - 1) else mask, pos)
            hidden.append(x)
        logits = self.classifier(self.output_norm(x))
        log_probs = F.log_softmax(logits.float(), dim=-1)
        if return_hidden:
            return log_probs, logits, hidden
        return log_probs


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())

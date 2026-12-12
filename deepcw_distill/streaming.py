"""Chunk-by-chunk inference for streaming students (cfg.causal, pos="rope", chunk set).

``StreamingStep`` wraps a trained ConformerCTC and runs one chunk at a time with
explicit state tensors, so it exports to ONNX with *fixed* shapes (good for
Core ML / NNAPI). For a model trained with chunk C and left_chunks L:

    input   spec   [B, 1, 2C, 65]   2C new spectrogram frames (15 ms each)
            state  (see init_state) caches for frontend, attention K/V, depthwise convs
    output  log_probs [B, C, 42]    C new encoder frames (30 ms each)
            new state

The result is identical to running the full model on the whole sequence
(see scripts/check_streaming.py).

With cfg.lookahead_chunks = 1 (top layer sees the next chunk) every step runs the lower
layers on the new chunk but finishes the top layer for the *previous* chunk, kept in the
state as "pend": the log_probs returned belong to the chunk before the one just fed. The
first step's output (no previous chunk yet) must be dropped; metadata "lookahead_chunks". Per chunk the cost no longer depends on how
much audio came before, only on C and the L*C cached frames.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import ConformerCTC, rope


class StreamingStep(nn.Module):
    def __init__(self, model: ConformerCTC):
        super().__init__()
        cfg = model.cfg
        if not (cfg.causal and cfg.pos == "rope" and cfg.chunk and cfg.frontend_norm == "batch"):
            raise ValueError("model is not a streaming student (needs causal, rope, chunk, batch frontend norm)")
        self.m = model.eval()
        self.C = cfg.chunk
        self.L = cfg.left_chunks * cfg.chunk
        self.heads = cfg.num_heads
        self.dh = cfg.d_model // cfg.num_heads
        self.k = cfg.conv_kernel
        self.fold = None
        if cfg.num_classes > 42:            # prosign tokens -> 42-class contract (see prosign.py)
            from .prosign import Fold42
            self.fold = Fold42()
        self.la = cfg.lookahead_chunks
        if self.la not in (0, 1):
            raise ValueError("streaming supports lookahead_chunks 0 or 1")

    def state_shapes(self, batch: int = 1) -> dict[str, tuple[int, ...]]:
        cfg = self.m.cfg
        shapes = {}
        chans = (1,) + tuple(cfg.frontend_channels)
        f = cfg.freq_bins
        for i in range(len(cfg.frontend_channels)):
            shapes[f"fe{i}"] = (batch, chans[i], 2, f)
            f = (f - 1) // 2 + 1
        for j in range(cfg.num_layers):
            shapes[f"k{j}"] = (batch, self.heads, self.L, self.dh)
            shapes[f"v{j}"] = (batch, self.heads, self.L, self.dh)
            shapes[f"cv{j}"] = (batch, cfg.d_model, self.k - 1)
        shapes["valid"] = (batch, self.L)
        if self.la:
            shapes["pend"] = (batch, self.C, cfg.d_model)      # input of the top layer, previous chunk
            shapes["pvalid"] = (batch, 1)                       # 1 once a previous chunk exists
            shapes["valid_top"] = (batch, self.L)               # top layer's K/V cache lags a chunk
        if cfg.num_classes > 42:
            shapes["ps"] = (batch, cfg.num_classes - 42)        # prosign probs of the last frame out
        return shapes

    def init_state(self, batch: int = 1, device=None) -> list[torch.Tensor]:
        return [torch.zeros(s, device=device) for s in self.state_shapes(batch).values()]

    def state_names(self) -> list[str]:
        return list(self.state_shapes().keys())

    def forward(self, spec: torch.Tensor, *state: torch.Tensor):
        m, cfg = self.m, self.m.cfg
        names = self.state_names()
        st = dict(zip(names, state))
        new = {}

        # frontend (causal 3x3 convs, cache = last 2 input frames per layer)
        x = spec
        for i, (conv, norm) in enumerate(zip(m.frontend.convs, m.frontend.norms)):
            xin = torch.cat([st[f"fe{i}"], x], dim=2)
            new[f"fe{i}"] = xin[:, :, -2:]
            x = F.relu(norm(conv(F.pad(xin, (1, 1, 0, 0)))))
        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)
        x = m.input_norm(m.input_projection(x))  # [B, C, D]

        valid = st["valid"]  # [B, L] 1 = cached frame is real
        kv_valid = torch.cat([valid, torch.ones(b, self.C, device=x.device, dtype=valid.dtype)], dim=1)
        new["valid"] = kv_valid[:, -self.L:]
        attn_mask = (kv_valid > 0.5)[:, None, None, :]  # [B,1,1,L+C] True = attend
        pos_q = torch.arange(self.C, device=x.device, dtype=torch.float32)
        pos_k = torch.arange(-self.L, self.C, device=x.device, dtype=torch.float32)

        top = len(m.encoder) - 1
        for j, blk in enumerate(m.encoder):
            if self.la and j == top:
                x = self._top_lookahead(blk, j, x, st, new, b)
                break
            x = x + 0.5 * blk.ffn1(x)
            y = blk.attn_norm(x)
            q, k, v = blk.self_attn.qkv(y)  # [B,H,C,dh]
            k_all = torch.cat([st[f"k{j}"], k], dim=2)
            v_all = torch.cat([st[f"v{j}"], v], dim=2)
            new[f"k{j}"] = k_all[:, :, -self.L:]
            new[f"v{j}"] = v_all[:, :, -self.L:]
            a = F.scaled_dot_product_attention(rope(q, pos_q), rope(k_all, pos_k), v_all, attn_mask=attn_mask)
            a = a.transpose(1, 2).reshape(b, self.C, -1)
            x = x + blk.self_attn.out_proj(a)
            # conv module with causal depthwise cache
            cm = blk.conv_module
            g = F.glu(cm.pointwise_in(cm.norm(x)), dim=-1).transpose(1, 2)  # [B,D,C]
            gin = torch.cat([st[f"cv{j}"], g], dim=2)
            new[f"cv{j}"] = gin[:, :, -(self.k - 1):]
            g = F.silu(cm.dw_norm(cm.depthwise(gin))).transpose(1, 2)
            x = x + cm.pointwise_out(g)
            x = x + 0.5 * blk.ffn2(x)
            x = blk.final_norm(x)

        log_probs = F.log_softmax(m.classifier(m.output_norm(x)).float(), dim=-1)
        if self.fold is not None:
            log_probs, ps = self.fold(log_probs, st["ps"])
            # with look-ahead the first step's output is a dummy: carry nothing from it
            new["ps"] = ps * st["pvalid"] if self.la else ps
        return (log_probs, *[new[n] for n in names])

    def _top_lookahead(self, blk, j, x_new, st, new, b):
        """Top layer with one chunk of look-ahead: finish the pending chunk p, attending to
        its left cache, itself and the new chunk c. Returns the top-layer output for p."""
        C = self.C
        x_p = st["pend"]
        new["pend"] = x_new
        pv = st["pvalid"]                                       # [B,1]
        new["pvalid"] = torch.ones_like(pv)
        xp = x_p + 0.5 * blk.ffn1(x_p)
        xc = x_new + 0.5 * blk.ffn1(x_new)
        qp, kp, vp = blk.self_attn.qkv(blk.attn_norm(xp))
        _, kc, vc = blk.self_attn.qkv(blk.attn_norm(xc))
        k_all = torch.cat([st[f"k{j}"], kp, kc], dim=2)
        v_all = torch.cat([st[f"v{j}"], vp, vc], dim=2)
        vt = st["valid_top"]
        kv_valid = torch.cat([vt, pv.expand(b, C), torch.ones(b, C, device=x_new.device, dtype=vt.dtype)], dim=1)
        new[f"k{j}"] = torch.cat([st[f"k{j}"], kp], dim=2)[:, :, -self.L:]
        new[f"v{j}"] = torch.cat([st[f"v{j}"], vp], dim=2)[:, :, -self.L:]
        new["valid_top"] = torch.cat([vt, pv.expand(b, C)], dim=1)[:, -self.L:]
        mask = (kv_valid > 0.5)[:, None, None, :]
        pos_q = torch.arange(C, device=x_new.device, dtype=torch.float32)
        pos_k = torch.arange(-self.L, 2 * C, device=x_new.device, dtype=torch.float32)
        a = F.scaled_dot_product_attention(rope(qp, pos_q), rope(k_all, pos_k), v_all, attn_mask=mask)
        x = xp + blk.self_attn.out_proj(a.transpose(1, 2).reshape(b, C, -1))
        cm = blk.conv_module
        g = F.glu(cm.pointwise_in(cm.norm(x)), dim=-1).transpose(1, 2)
        gin = torch.cat([st[f"cv{j}"], g], dim=2)
        # the very first step has no real pending chunk: keep the (zero) conv history as is
        pvf = pv[:, :, None]
        new[f"cv{j}"] = pvf * gin[:, :, -(self.k - 1):] + (1 - pvf) * st[f"cv{j}"]
        g = F.silu(cm.dw_norm(cm.depthwise(gin))).transpose(1, 2)
        x = x + cm.pointwise_out(g)
        x = x + 0.5 * blk.ffn2(x)
        return blk.final_norm(x)


def export_streaming_onnx(model: ConformerCTC, path: str, opset: int = 18) -> list[str]:
    step = StreamingStep(model).eval()
    names = step.state_names()
    spec = torch.zeros(1, 1, 2 * step.C, model.cfg.freq_bins)
    state = step.init_state(1)
    torch.onnx.export(
        step, (spec, *state), path,
        input_names=["spectrogram"] + [f"in_{n}" for n in names],
        output_names=["log_probs"] + [f"out_{n}" for n in names],
        opset_version=opset, dynamo=False,
    )
    return names

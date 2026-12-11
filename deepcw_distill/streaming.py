"""Chunk-by-chunk inference for streaming students (cfg.causal, pos="rope", chunk set).

``StreamingStep`` wraps a trained ConformerCTC and runs one chunk at a time with
explicit state tensors, so it exports to ONNX with *fixed* shapes (good for
Core ML / NNAPI). For a model trained with chunk C and left_chunks L:

    input   spec   [B, 1, 2C, 65]   2C new spectrogram frames (15 ms each)
            state  (see init_state) caches for frontend, attention K/V, depthwise convs
    output  log_probs [B, C, 42]    C new encoder frames (30 ms each)
            new state

The result is identical to running the full model on the whole sequence
(see scripts/check_streaming.py). Per chunk the cost no longer depends on how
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

        for j, blk in enumerate(m.encoder):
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
        return (log_probs, *[new[n] for n in names])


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

"""decoder-only Transformer. 입력 = 토큰 임베딩 + (가사·[Syl] 칸이면) 초성·중성·종성 임베딩 합 + 위치 임베딩."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, h, ff, p):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.h, self.p = h, p
        self.drop = nn.Dropout(p)

    def forward(self, x, pad_mask=None):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.p if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.proj(y))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x


class L2MTx(nn.Module):
    def __init__(self, vocab_size: int, mcfg, max_len: int):
        super().__init__()
        d = mcfg.d_model
        self.tok = nn.Embedding(vocab_size, d)
        self.cho = nn.Embedding(20, d, padding_idx=0)
        self.jung = nn.Embedding(22, d, padding_idx=0)
        self.jong = nn.Embedding(29, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        self.drop = nn.Dropout(mcfg.dropout)
        self.blocks = nn.ModuleList([Block(d, mcfg.n_head, mcfg.d_ff, mcfg.dropout) for _ in range(mcfg.n_layer)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight") or n.endswith("ff.2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * mcfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].zero_()

    def forward(self, ids, jamo):
        """ids [B,T], jamo [B,T,3] → logits [B,T,V]"""
        T = ids.shape[1]
        x = self.tok(ids) + self.cho(jamo[..., 0]) + self.jung(jamo[..., 1]) + self.jong(jamo[..., 2])
        x = x + self.pos(torch.arange(T, device=ids.device))[None]
        x = self.drop(x)
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

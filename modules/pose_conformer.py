"""Pose Conformer for CSLR, adapted from the Signer-Invariant Conformer of Haque et al. (arXiv 2508.09372; class
SOTA_CSLR in Update_MSLR-2025/src/mamba_transformer.py of github.com/rezwanh001/MSLR-Pose86K-CSLR-Isharah, commit
e5165ce3, MIT licence): flattened keypoint coordinates -> Conv1d/BatchNorm/ReLU temporal encoder -> linear projection
-> sinusoidal positions -> Conformer blocks -> LayerNorm + linear CTC classifier.

Changes for this pipeline (see slr_network.PoseConformer_CTC): the strides of the encoder are configurable (the
feeder already keeps every second frame); the steps beyond each sequence's length (minibatch padding) are set to zero
before every convolution and after every block and are ignored by self-attention, so that the outputs of a sequence
do not depend on the other sequences of its minibatch in evaluation (in training the BatchNorm statistics still
include the zeroed steps); a second CTC classifier reads the projected encoder output before any attention (the local
read-out).
"""
import math

import torch
import torch.nn as nn


class SinusoidalPositions(nn.Module):
    def __init__(self, d_model, max_len=2000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(1), persistent=False)  # T, 1, D

    def forward(self, x):  # x: T, B, D
        return x + self.pe[:x.size(0)]


class ConformerBlock(nn.Module):
    """As in SOTA_CSLR: half-step feed-forward, self-attention, depthwise convolution module, half-step feed-forward,
    final LayerNorm (no LayerNorm before the attention, as published)."""

    def __init__(self, d_model, n_heads, ff_mult=4, dropout=0.1, conv_kernel=3):
        super().__init__()

        def ffn():
            return nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, ff_mult * d_model), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(ff_mult * d_model, d_model), nn.Dropout(dropout))
        self.ffn1, self.ffn2 = ffn(), ffn()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.conv_norm = nn.LayerNorm(d_model)
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, 2 * d_model, kernel_size=1),
            nn.GLU(dim=1),
            nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, padding=conv_kernel // 2, groups=d_model),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, pad_mask):  # x: T, B, D; pad_mask: B, T, True beyond the sequence length
        keep = (~pad_mask).T.unsqueeze(-1).to(x.dtype)  # T, B, 1
        x = x + 0.5 * self.ffn1(x)
        x = x + self.self_attn(x, x, x, key_padding_mask=pad_mask, need_weights=False)[0]
        y = self.conv[:2](self.conv_norm(x).permute(1, 2, 0))  # pointwise convolution and GLU: B, D, T
        x = x + self.conv[2:](y * keep.permute(1, 2, 0)).permute(2, 0, 1)  # padding zeroed before the depthwise one
        x = x + 0.5 * self.ffn2(x)
        return self.norm(x) * keep


class PoseConformer(nn.Module):
    """Returns the local features (after the projection) and the contextual features (after the Conformer blocks),
    both T', B, D, and the output lengths."""

    def __init__(self, input_size, enc_channels=(512, 512, 768, 1024), enc_strides=(1, 2, 2, 1), d_model=512,
                 n_layers=6, n_heads=8, ff_mult=4, dropout=0.3, conv_kernel=3):
        super().__init__()
        layers, c_in = [], input_size
        for c_out, s in zip(enc_channels, enc_strides):
            layers.append(nn.Sequential(nn.Conv1d(c_in, c_out, kernel_size=3, stride=s, padding=1),
                                        nn.BatchNorm1d(c_out), nn.ReLU()))
            c_in = c_out
        self.temporal_encoder = nn.ModuleList(layers)
        self.enc_strides = enc_strides
        self.proj = nn.Linear(c_in, d_model)
        self.pos_enc = SinusoidalPositions(d_model)
        self.blocks = nn.ModuleList([ConformerBlock(d_model, n_heads, ff_mult, dropout, conv_kernel)
                                     for _ in range(n_layers)])

    @staticmethod
    def conv_len(len_x, stride):  # Conv1d(kernel 3, padding 1, stride s): floor((L - 1) / s) + 1
        return torch.div(len_x - 1, stride, rounding_mode='floor') + 1

    def out_len(self, len_x):
        for s in self.enc_strides:
            len_x = self.conv_len(len_x, s)
        return len_x

    @staticmethod
    def zero_padding(feat, lengths):  # feat: B, C, T
        keep = torch.arange(feat.size(2), device=feat.device)[None] < lengths.to(feat.device)[:, None]
        return feat * keep.unsqueeze(1).to(feat.dtype)

    def forward(self, x, len_x):  # x: B, T, C
        lengths = len_x.cpu()
        feat = self.zero_padding(x.transpose(1, 2), lengths)  # B, C, T
        for layer, s in zip(self.temporal_encoder, self.enc_strides):
            lengths = self.conv_len(lengths, s)
            feat = self.zero_padding(layer(feat), lengths)
        local = self.proj(feat.permute(2, 0, 1))  # T', B, D
        pad_mask = torch.arange(local.size(0))[None] >= lengths[:, None]
        keep = (~pad_mask).T.unsqueeze(-1).to(local.device, local.dtype)
        ctx = self.pos_enc(local) * keep
        for block in self.blocks:
            ctx = block(ctx, pad_mask.to(x.device))
        return local * keep, ctx, lengths

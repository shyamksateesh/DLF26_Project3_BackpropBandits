"""A small decoder-only transformer, written out explicitly.

We write the blocks by hand (rather than using nn.TransformerEncoderLayer) for two
reasons: so every parameter has a readable name we can point at (the embedding W_E
for the Fourier measure, the matrices for the norm constraint), and so the dropout
placement is visible rather than buried in a library default.

Architecture (pre-LayerNorm, as in GPT-2):
    h = token_embed(x) + pos_embed
    for each block:  h = h + Dropout(Attn(LN(h)));  h = h + Dropout(MLP(LN(h)))
    logits = Unembed(LN(h at the '=' position))
Input is always the 3 tokens [a, b, =]; the answer is read from the last position.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SEQ_LEN = 3  # [a, b, =]


class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        # Causal mask, matching Power et al.'s decoder-only model. With the answer read
        # at the last position it changes nothing for that position, but it keeps the
        # earlier positions' computation identical to a standard decoder.
        mask = torch.tril(torch.ones(SEQ_LEN, SEQ_LEN, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        batch, seq, d_model = h.shape
        q, k, v = self.qkv(h).split(d_model, dim=-1)
        # (batch, seq, d_model) -> (batch, heads, seq, d_head)
        q = q.view(batch, seq, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(batch, seq, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(batch, seq, self.n_heads, self.d_head).transpose(1, 2)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)
        scores = scores.masked_fill(~self.causal_mask[:seq, :seq], float("-inf"))
        weights = self.attn_dropout(scores.softmax(dim=-1))
        mixed = (weights @ v).transpose(1, 2).reshape(batch, seq, d_model)
        return self.out(mixed)


class MLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.fc_in = nn.Linear(d_model, d_mlp)
        self.fc_out = nn.Linear(d_mlp, d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc_out(F.relu(self.fc_in(h)))


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_mlp: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = Attention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, d_mlp)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = h + self.resid_dropout(self.attn(self.ln1(h)))
        h = h + self.resid_dropout(self.mlp(self.ln2(h)))
        return h


class Transformer(nn.Module):
    def __init__(self, modulus: int, n_layers: int, d_model: int, n_heads: int, d_mlp: int,
                 dropout: float = 0.0):
        super().__init__()
        self.modulus = modulus
        vocab = modulus + 1  # numbers 0..p-1 plus '='
        self.tok_embed = nn.Embedding(vocab, d_model)
        # Small init for positions so they do not swamp the token embedding at the start.
        self.pos_embed = nn.Parameter(torch.randn(SEQ_LEN, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, d_mlp, dropout) for _ in range(n_layers)])
        self.ln_final = nn.LayerNorm(d_model)
        self.unembed = nn.Linear(d_model, modulus)  # outputs only the p possible answers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok_embed(x) + self.pos_embed
        for block in self.blocks:
            h = block(h)
        return self.unembed(self.ln_final(h[:, -1]))

    def number_embeddings(self) -> torch.Tensor:
        """W_E rows for the p number tokens only (excludes '='), shape (p, d_model).
        This is the matrix whose Fourier spectrum we track."""
        return self.tok_embed.weight[: self.modulus]

    def matrix_parameters(self) -> list[nn.Parameter]:
        """The parameter group the norm constraint acts on (see NOTES.md, deviations).

        Rule: every parameter with 2 or more dimensions, i.e. the embeddings, the
        attention projections, the MLP matrices and the unembedding. Excluded: all
        biases and the LayerNorm gains/biases (all 1-D). Rescaling LayerNorm gains
        would directly rescale activations, which is not what a weight-norm
        constraint is meant to do, and biases carry no "capacity" in the sense
        Omnigrok's norm argument is about.
        """
        return [p for p in self.parameters() if p.ndim >= 2]


def build_model(cfg: dict) -> Transformer:
    reg = cfg["regularizer"]
    dropout = reg["strength"] if reg["type"] == "dropout" else 0.0
    m = cfg["model"]
    return Transformer(modulus=cfg["task"]["modulus"], n_layers=m["n_layers"],
                       d_model=m["d_model"], n_heads=m["n_heads"], d_mlp=m["d_mlp"],
                       dropout=dropout)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

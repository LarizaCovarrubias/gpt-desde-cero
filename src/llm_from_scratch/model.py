"""GPT adaptado con fines educativos de Sebastian Raschka/LLMs-from-scratch.

El código upstream se distribuye bajo Apache-2.0. Consulta ATTRIBUTION.md y
LICENSE en la raíz del repositorio.
"""

from collections.abc import Mapping

import torch
from torch import nn

from .attention import MultiHeadAttention


class LayerNorm(nn.Module):
    """Normalización por la última dimensión con escala y desplazamiento."""

    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    """Aproximación tanh de la activación GELU."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coefficient = (2.0 / torch.pi) ** 0.5
        return 0.5 * x * (
            1 + torch.tanh(coefficient * (x + 0.044715 * torch.pow(x, 3)))
        )


class FeedForward(nn.Module):
    """MLP que expande a cuatro veces emb_dim y vuelve a emb_dim."""

    def __init__(self, cfg: Mapping[str, int | float | bool]) -> None:
        super().__init__()
        emb_dim = int(cfg["emb_dim"])
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TransformerBlock(nn.Module):
    """Bloque Transformer pre-norm con dos conexiones residuales."""

    def __init__(self, cfg: Mapping[str, int | float | bool]) -> None:
        super().__init__()
        emb_dim = int(cfg["emb_dim"])
        self.att = MultiHeadAttention(
            d_in=emb_dim,
            d_out=emb_dim,
            context_length=int(cfg["context_length"]),
            num_heads=int(cfg["n_heads"]),
            dropout=float(cfg["drop_rate"]),
            qkv_bias=bool(cfg["qkv_bias"]),
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(emb_dim)
        self.norm2 = LayerNorm(emb_dim)
        self.drop_shortcut = nn.Dropout(float(cfg["drop_rate"]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        return x + shortcut


class GPTModel(nn.Module):
    """Modelo GPT decoder-only configurado mediante un diccionario."""

    def __init__(self, cfg: Mapping[str, int | float | bool]) -> None:
        super().__init__()
        self.cfg = dict(cfg)
        vocab_size = int(cfg["vocab_size"])
        context_length = int(cfg["context_length"])
        emb_dim = int(cfg["emb_dim"])
        self.tok_emb = nn.Embedding(vocab_size, emb_dim)
        self.pos_emb = nn.Embedding(context_length, emb_dim)
        self.drop_emb = nn.Dropout(float(cfg["drop_rate"]))
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(int(cfg["n_layers"]))]
        )
        self.final_norm = LayerNorm(emb_dim)
        self.out_head = nn.Linear(emb_dim, vocab_size, bias=False)

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        _, seq_len = in_idx.shape
        if seq_len > self.pos_emb.num_embeddings:
            raise ValueError("La secuencia excede context_length.")
        tok_embeds = self.tok_emb(in_idx)
        pos_ids = torch.arange(seq_len, device=in_idx.device)
        pos_embeds = self.pos_emb(pos_ids)
        x = self.drop_emb(tok_embeds + pos_embeds)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        return self.out_head(x)

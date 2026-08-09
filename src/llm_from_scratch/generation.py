"""Generación adaptada con fines educativos de Sebastian Raschka/LLMs-from-scratch.

El código upstream se distribuye bajo Apache-2.0. Consulta ATTRIBUTION.md y
LICENSE en la raíz del repositorio.
"""

from typing import Protocol

import torch
from torch import nn


class TextTokenizer(Protocol):
    def encode(self, text: str, **kwargs: object) -> list[int]: ...
    def decode(self, token_ids: list[int]) -> str: ...


def text_to_token_ids(text: str, tokenizer: TextTokenizer) -> torch.Tensor:
    """Convierte texto en un batch de un elemento."""
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(encoded).unsqueeze(0)


def token_ids_to_text(token_ids: torch.Tensor, tokenizer: TextTokenizer) -> str:
    """Decodifica un batch de un elemento."""
    return tokenizer.decode(token_ids.squeeze(0).tolist())


def generate_text_simple(
    model: nn.Module, idx: torch.Tensor, max_new_tokens: int, context_size: int
) -> torch.Tensor:
    """Genera tokens mediante decodificación greedy."""
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        idx_next = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


def generate(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    eos_id: int | None = None,
) -> torch.Tensor:
    """Genera con greedy o sampling opcional con temperatura y top-k."""
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)[:, -1, :]
        if top_k is not None:
            top_logits, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
            threshold = top_logits[:, -1, None]
            logits = logits.masked_fill(logits < threshold, -torch.inf)
        if temperature > 0.0:
            probabilities = torch.softmax(logits / temperature, dim=-1)
            idx_next = torch.multinomial(probabilities, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        if eos_id is not None and torch.all(idx_next == eos_id):
            break
        idx = torch.cat((idx, idx_next), dim=1)
    return idx

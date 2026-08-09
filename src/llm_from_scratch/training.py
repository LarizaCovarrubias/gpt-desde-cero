"""Entrenamiento adaptado con fines educativos de Sebastian Raschka/LLMs-from-scratch.

El código upstream se distribuye bajo Apache-2.0. Consulta ATTRIBUTION.md y
LICENSE en la raíz del repositorio.
"""

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .generation import generate_text_simple, text_to_token_ids, token_ids_to_text


def calc_lm_loss_batch(
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    model: nn.Module,
    device: torch.device | str,
) -> torch.Tensor:
    """Calcula cross-entropy de siguiente token para un batch."""
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    return F.cross_entropy(logits.flatten(0, 1), target_batch.flatten())


def calc_lm_loss_loader(
    data_loader: Any,
    model: nn.Module,
    device: torch.device | str,
    num_batches: int | None = None,
) -> float:
    """Promedia la loss de modelado de lenguaje sobre un DataLoader."""
    if len(data_loader) == 0:
        return float("nan")
    num_batches = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    total_loss = 0.0
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break
        total_loss += calc_lm_loss_batch(input_batch, target_batch, model, device).item()
    return total_loss / num_batches


def evaluate_lm(
    model: nn.Module,
    train_loader: Any,
    val_loader: Any,
    device: torch.device | str,
    eval_iter: int,
) -> tuple[float, float]:
    """Evalúa loss en train y validation y restaura el modo de entrenamiento."""
    model.eval()
    with torch.no_grad():
        train_loss = calc_lm_loss_loader(train_loader, model, device, eval_iter)
        val_loss = calc_lm_loss_loader(val_loader, model, device, eval_iter)
    model.train()
    return train_loss, val_loss


def _generate_and_print_sample(
    model: nn.Module,
    tokenizer: Any,
    device: torch.device | str,
    start_context: str,
    max_new_tokens: int = 12,
) -> None:
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(model, encoded, max_new_tokens, context_size)
    print(token_ids_to_text(token_ids.cpu(), tokenizer).replace("\n", " "))
    model.train()


def train_language_model(
    model: nn.Module,
    train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    val_loader: Any,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
    start_context: str,
    tokenizer: Any,
) -> tuple[list[float], list[float], list[int]]:
    """Ejecuta el bucle educativo de pretraining del notebook 04."""
    train_losses: list[float] = []
    val_losses: list[float] = []
    track_tokens_seen: list[int] = []
    tokens_seen, global_step = 0, -1
    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_lm_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_lm(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(
                    f"Ep {epoch + 1} (Step {global_step:03d}): "
                    f"Train {train_loss:.3f}, Val {val_loss:.3f}"
                )
        _generate_and_print_sample(model, tokenizer, device, start_context)
    return train_losses, val_losses, track_tokens_seen

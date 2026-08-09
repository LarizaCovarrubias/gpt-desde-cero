"""Clasificación adaptada con fines educativos de Sebastian Raschka/LLMs-from-scratch.

El código upstream se distribuye bajo Apache-2.0. Consulta ATTRIBUTION.md y
LICENSE en la raíz del repositorio.
"""

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def prepare_model_for_classification(model: nn.Module, num_classes: int = 2) -> nn.Module:
    """Aplica la estrategia del proyecto: cabeza, último bloque y norma entrenables."""
    for param in model.parameters():
        param.requires_grad = False
    emb_dim = model.tok_emb.embedding_dim
    model.out_head = nn.Linear(emb_dim, num_classes).to(model.tok_emb.weight.device)
    for param in model.trf_blocks[-1].parameters():
        param.requires_grad = True
    for param in model.final_norm.parameters():
        param.requires_grad = True
    return model


def calc_classification_loss_batch(
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    model: nn.Module,
    device: torch.device | str,
) -> torch.Tensor:
    """Calcula cross-entropy sobre los logits del último token."""
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    class_logits = model(input_batch)[:, -1, :]
    return F.cross_entropy(class_logits, target_batch)


def calc_classification_loss_loader(
    loader: Any,
    model: nn.Module,
    device: torch.device | str,
    num_batches: int | None = None,
) -> float:
    """Promedia la loss de clasificación sobre un DataLoader."""
    if len(loader) == 0:
        return float("nan")
    num_batches = len(loader) if num_batches is None else min(num_batches, len(loader))
    total = 0.0
    for i, (inputs, targets) in enumerate(loader):
        if i >= num_batches:
            break
        total += calc_classification_loss_batch(inputs, targets, model, device).item()
    return total / num_batches


def calc_accuracy_loader(
    data_loader: Any,
    model: nn.Module,
    device: torch.device | str,
    num_batches: int | None = None,
) -> float:
    """Calcula accuracy usando la representación del último token."""
    model.eval()
    correct, num_examples = 0, 0
    num_batches = (
        len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    )
    with torch.no_grad():
        for i, (inputs, targets) in enumerate(data_loader):
            if i >= num_batches:
                break
            inputs, targets = inputs.to(device), targets.to(device)
            predicted = torch.argmax(model(inputs)[:, -1, :], dim=-1)
            correct += (predicted == targets).sum().item()
            num_examples += targets.numel()
    return correct / num_examples if num_examples else float("nan")


def evaluate_classifier(
    model: nn.Module,
    train_loader: Any,
    val_loader: Any,
    device: torch.device | str,
    eval_iter: int,
) -> tuple[float, float]:
    """Evalúa loss en train y validation y restaura el modo de entrenamiento."""
    model.eval()
    with torch.no_grad():
        train_loss = calc_classification_loss_loader(
            train_loader, model, device, eval_iter
        )
        val_loss = calc_classification_loss_loader(val_loader, model, device, eval_iter)
    model.train()
    return train_loss, val_loss


def train_classifier(
    model: nn.Module,
    train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    val_loader: Any,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
    num_epochs: int,
    eval_freq: int,
    eval_iter: int,
) -> tuple[list[float], list[float], list[float], list[float], int]:
    """Ejecuta el bucle de fine-tuning para clasificación del notebook 05."""
    train_losses: list[float] = []
    val_losses: list[float] = []
    train_accs: list[float] = []
    val_accs: list[float] = []
    examples_seen, global_step = 0, -1
    for epoch in range(num_epochs):
        model.train()
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            loss = calc_classification_loss_batch(inputs, targets, model, device)
            loss.backward()
            optimizer.step()
            examples_seen += inputs.shape[0]
            global_step += 1
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_classifier(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(
                    f"Ep {epoch + 1} Step {global_step:03d}: "
                    f"Train {train_loss:.3f}, Val {val_loss:.3f}"
                )
        train_accs.append(calc_accuracy_loader(train_loader, model, device, eval_iter))
        val_accs.append(calc_accuracy_loader(val_loader, model, device, eval_iter))
        print(f"Accuracy train/val: {train_accs[-1]:.3f}/{val_accs[-1]:.3f}")
    return train_losses, val_losses, train_accs, val_accs, examples_seen


def classify_text(
    text: str,
    model: nn.Module,
    tokenizer: Any,
    device: torch.device | str,
    max_length: int | None = None,
    pad_token_id: int = 50256,
) -> str:
    """Clasifica texto como spam o not spam respetando el contexto del modelo."""
    model.eval()
    supported = model.pos_emb.weight.shape[0]
    effective_max_length = supported if max_length is None else min(max_length, supported)
    input_ids = tokenizer.encode(text)[:effective_max_length]
    input_ids += [pad_token_id] * (effective_max_length - len(input_ids))
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)
    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]
    return "spam" if torch.argmax(logits, dim=-1).item() == 1 else "not spam"

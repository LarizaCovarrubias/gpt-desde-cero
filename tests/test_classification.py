import math

import torch
from torch.utils.data import DataLoader, TensorDataset

from llm_from_scratch.classification import (
    calc_accuracy_loader,
    calc_classification_loss_batch,
    classify_text,
    prepare_model_for_classification,
)
from llm_from_scratch.model import GPTModel


CONFIG = {
    "vocab_size": 29,
    "context_length": 8,
    "emb_dim": 8,
    "n_heads": 2,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": False,
}


class TinyTokenizer:
    def encode(self, text, **kwargs):
        return [ord(char) % (CONFIG["vocab_size"] - 1) + 1 for char in text]


def classified_model():
    return prepare_model_for_classification(GPTModel(CONFIG), num_classes=2)


def test_prepare_model_uses_expected_trainable_layers():
    model = classified_model()
    assert model.out_head.out_features == 2
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    assert trainable
    assert all(
        name.startswith(("out_head.", "trf_blocks.1.", "final_norm."))
        for name in trainable
    )
    assert any(name.startswith("out_head.") for name in trainable)
    assert any(name.startswith("trf_blocks.1.") for name in trainable)
    assert any(name.startswith("final_norm.") for name in trainable)


def test_classification_loss_and_accuracy_are_valid():
    model = classified_model()
    inputs = torch.randint(0, CONFIG["vocab_size"], (4, 5))
    labels = torch.tensor([0, 1, 0, 1])
    loss = calc_classification_loss_batch(inputs, labels, model, "cpu")
    loader = DataLoader(TensorDataset(inputs, labels), batch_size=2)
    accuracy = calc_accuracy_loader(loader, model, "cpu")
    assert math.isfinite(loss.item())
    assert 0 <= accuracy <= 1


def test_classify_text_supports_none_and_explicit_max_length():
    model = classified_model()
    tokenizer = TinyTokenizer()
    for max_length in (None, 4):
        prediction = classify_text(
            "mensaje de prueba",
            model,
            tokenizer,
            "cpu",
            max_length=max_length,
            pad_token_id=0,
        )
        assert prediction in {"spam", "not spam"}

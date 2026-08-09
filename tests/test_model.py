import torch

from llm_from_scratch.model import GPTModel, LayerNorm


TINY_CONFIG = {
    "vocab_size": 31,
    "context_length": 8,
    "emb_dim": 12,
    "n_heads": 3,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": False,
}


def test_gpt_model_output_shape():
    model = GPTModel(TINY_CONFIG)
    inputs = torch.randint(0, TINY_CONFIG["vocab_size"], (2, 6))
    assert model(inputs).shape == (2, 6, TINY_CONFIG["vocab_size"])


def test_layer_norm_has_zero_mean_and_unit_variance():
    inputs = torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 8.0]])
    output = LayerNorm(3)(inputs)
    assert torch.allclose(output.mean(dim=-1), torch.zeros(2), atol=1e-6)
    assert torch.allclose(
        output.var(dim=-1, unbiased=False), torch.ones(2), atol=2e-5
    )

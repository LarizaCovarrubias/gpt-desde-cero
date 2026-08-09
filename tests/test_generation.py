import torch

from llm_from_scratch.generation import generate, generate_text_simple
from llm_from_scratch.model import GPTModel


CONFIG = {
    "vocab_size": 23,
    "context_length": 8,
    "emb_dim": 8,
    "n_heads": 2,
    "n_layers": 1,
    "drop_rate": 0.0,
    "qkv_bias": False,
}


def test_generate_text_simple_adds_exact_token_count():
    model = GPTModel(CONFIG).eval()
    prompt = torch.tensor([[1, 2, 3]])
    output = generate_text_simple(model, prompt, max_new_tokens=3, context_size=8)
    assert output.shape == (1, 6)


def test_generate_temperature_zero_uses_greedy_path():
    model = GPTModel(CONFIG).eval()
    prompt = torch.tensor([[1, 2]])
    output = generate(
        model, prompt, max_new_tokens=2, context_size=8, temperature=0
    )
    assert output.shape == (1, 4)

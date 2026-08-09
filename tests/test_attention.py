import pytest
import torch

from llm_from_scratch.attention import MultiHeadAttention


def test_multi_head_attention_output_shape():
    layer = MultiHeadAttention(6, 8, context_length=5, dropout=0.0, num_heads=4)
    output = layer(torch.randn(2, 5, 6))
    assert output.shape == (2, 5, 8)


def test_d_out_must_be_divisible_by_num_heads():
    with pytest.raises(AssertionError):
        MultiHeadAttention(6, 7, context_length=5, dropout=0.0, num_heads=2)


def test_causal_attention_does_not_see_future_tokens():
    torch.manual_seed(123)
    layer = MultiHeadAttention(4, 4, context_length=6, dropout=0.0, num_heads=2)
    layer.eval()
    original = torch.randn(1, 6, 4)
    modified = original.clone()
    modified[:, 4, :] += 100
    with torch.no_grad():
        output_original = layer(original)
        output_modified = layer(modified)
    assert torch.allclose(output_original[:, :4], output_modified[:, :4], atol=1e-6)

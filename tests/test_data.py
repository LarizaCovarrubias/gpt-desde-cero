import pandas as pd
import torch

from llm_from_scratch.data import GPTDatasetV1, SpamDataset


class CharacterTokenizer:
    def encode(self, text, **kwargs):
        return [ord(char) % 50 + 1 for char in text]


def test_gpt_dataset_targets_are_shifted_one_token():
    dataset = GPTDatasetV1("abcdefgh", CharacterTokenizer(), max_length=4, stride=2)
    inputs, targets = dataset[0]
    assert torch.equal(inputs[1:], targets[:-1])
    assert inputs.shape == targets.shape == (4,)


def test_spam_dataset_tokenizes_truncates_pads_and_returns_integer_label(tmp_path):
    csv_path = tmp_path / "spam.csv"
    pd.DataFrame(
        {"Text": ["abcdef", "xy"], "Label": [1, 0]}
    ).to_csv(csv_path, index=False)
    dataset = SpamDataset(csv_path, CharacterTokenizer(), max_length=4, pad_token_id=0)

    first_tokens, first_label = dataset[0]
    second_tokens, second_label = dataset[1]
    assert len(first_tokens) == len(second_tokens) == dataset.max_length == 4
    assert first_tokens.tolist() == CharacterTokenizer().encode("abcdef")[:4]
    assert second_tokens[-2:].tolist() == [0, 0]
    assert first_label.dtype == second_label.dtype == torch.long
    assert first_label.item() == 1

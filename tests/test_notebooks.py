import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "01_text_processing.ipynb",
    "02_attention.ipynb",
    "03_gpt_architecture.ipynb",
    "04_pretraining.ipynb",
    "05_classification_finetuning.ipynb",
}


def test_exactly_five_canonical_notebooks_are_valid_and_portable():
    paths = list((ROOT / "notebooks").glob("*.ipynb"))
    assert {path.name for path in paths} == EXPECTED
    assert all("(1)" not in path.name and "(2)" not in path.name for path in paths)
    for path in paths:
        raw = path.read_text(encoding="utf-8")
        notebook = json.loads(raw)
        source = "".join(
            "".join(cell.get("source", [])) for cell in notebook.get("cells", [])
        )
        assert "/home/" not in source
        assert "C:\\\\Users\\\\" not in source
        assert not any(
            output.get("output_type") == "error"
            for cell in notebook.get("cells", [])
            for output in cell.get("outputs", [])
        )

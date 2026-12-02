import json

import pytest

from src import evaluate
from src.data import format_prompt, load_dataset, prepare_example, tokenize_dataset
from src.evaluate import evaluate_model, parse_label


def test_prepare_example_strips_text_and_normalizes_label():
    result = prepare_example({"text": "  Cache is down.  ", "label": " Networking "})

    assert result == {"text": "Cache is down.", "label": "networking"}


@pytest.mark.parametrize(
    "example",
    [
        {"text": "", "label": "database"},
        {"text": "Slow API", "label": "   "},
        {"text": "Slow API"},
        "not a dictionary",
    ],
)
def test_prepare_example_rejects_invalid_examples(example):
    with pytest.raises(ValueError):
        prepare_example(example)


def test_load_dataset_rejects_json_that_is_not_a_list(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"text": "Slow API", "label": "performance"}))

    with pytest.raises(ValueError, match="list"):
        load_dataset(path)


def test_tokenize_dataset_builds_training_text_and_masks_padding():
    class FakeTokenizer:
        eos_token = "<eos>"

        def __init__(self):
            self.texts = []

        def __call__(self, text, truncation, max_length, padding):
            self.texts.append(text)
            return {"input_ids": [5, 6, 0], "attention_mask": [1, 1, 0]}

    tokenizer = FakeTokenizer()
    result = tokenize_dataset([{"text": "Slow API", "label": "performance"}], tokenizer)

    assert result[0]["labels"] == [5, 6, -100]
    assert tokenizer.texts[0] == f"{format_prompt('Slow API')} performance<eos>"


def test_parse_label_prefers_known_labels():
    labels = ["database", "networking"]

    assert parse_label(" networking issue", labels) == "networking"
    assert parse_label("Database.", None) == "database"
    assert parse_label("", labels) == ""


def test_evaluate_model_counts_correct_predictions(monkeypatch):
    answers = {"one": "database", "two": "database"}

    def fake_predict(model, tokenizer, text, labels=None):
        return answers[text]

    monkeypatch.setattr(evaluate, "predict", fake_predict)
    result = evaluate_model(
        object(),
        object(),
        [
            {"text": "one", "label": "database"},
            {"text": "two", "label": "networking"},
        ],
    )

    assert result["correct_predictions"] == 1
    assert result["accuracy"] == 0.5
    assert result["errors"] == 0
    assert result["predictions"][1]["predicted"] == "database"

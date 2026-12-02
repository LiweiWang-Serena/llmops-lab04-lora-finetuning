"""Dataset loading, preparation, and tokenization helpers."""

import json

from . import config


def format_prompt(text):
    """Build the prompt shared by training and evaluation."""
    return f"Issue: {text}\nLabel:"


def load_dataset(path):
    """Load a JSON list of labeled issue examples."""
    with open(path, encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("dataset must be a JSON list of examples")
    if not data:
        raise ValueError("dataset must contain at least one example")
    return [prepare_example(example) for example in data]


def prepare_example(example):
    """Validate and normalize one issue example."""
    if not isinstance(example, dict):
        raise ValueError("each example must be a dictionary")

    text = example.get("text")
    label = example.get("label")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("example text must be a non-empty string")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("example label must be a non-empty string")

    return {"text": text.strip(), "label": label.strip().lower()}


def tokenize_dataset(dataset, tokenizer, max_length=config.MAX_LENGTH):
    """Tokenize prepared examples with a Hugging Face tokenizer."""
    eos_token = getattr(tokenizer, "eos_token", None) or ""
    tokenized = []
    for example in dataset:
        text = f"{format_prompt(example['text'])} {example['label']}{eos_token}"
        encoded = tokenizer(
            text, truncation=True, max_length=max_length, padding="max_length"
        )
        input_ids = list(encoded["input_ids"])
        attention_mask = list(encoded.get("attention_mask", [1] * len(input_ids)))
        # Padding positions get -100 so the loss ignores them.
        labels = [
            token_id if mask == 1 else -100
            for token_id, mask in zip(input_ids, attention_mask)
        ]
        tokenized.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
        )
    return tokenized

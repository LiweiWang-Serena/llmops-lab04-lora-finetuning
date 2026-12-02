"""Evaluation helpers for base and fine-tuned models."""

from . import config
from .data import format_prompt, load_dataset
from .model import load_base_model, load_tokenizer


def load_finetuned_model(model_name, adapter_path):
    """Load a base model with a saved PEFT adapter."""
    from peft import PeftModel

    tokenizer = load_tokenizer(model_name)
    model = PeftModel.from_pretrained(load_base_model(model_name), adapter_path)
    model.eval()
    return model, tokenizer


def parse_label(generated, labels=None):
    """Turn generated text into a label, preferring known label names."""
    text = generated.strip().lower()
    if labels:
        found = {label: text.find(label) for label in labels if label in text}
        if found:
            return min(found, key=found.get)
    words = text.split()
    return words[0].strip(".,:;!?\"'") if words else ""


def predict(model, tokenizer, text, labels=None, max_new_tokens=5):
    """Generate a label prediction for one issue."""
    inputs = tokenizer(format_prompt(text), return_tensors="pt")
    prompt_length = len(inputs["input_ids"][0])
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=getattr(tokenizer, "eos_token_id", None),
    )
    new_tokens = output_ids[0][prompt_length:]
    generated = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return parse_label(generated, labels)


def evaluate_model(model, tokenizer, test_data):
    """Calculate total examples, correct predictions, and accuracy."""
    labels = sorted({example["label"] for example in test_data})
    predictions = []
    correct = 0
    errors = 0
    for example in test_data:
        try:
            predicted = predict(model, tokenizer, example["text"], labels=labels)
            error = None
        except Exception as exc:  # one failed example should not stop evaluation
            predicted, error = None, str(exc)
            errors += 1
        is_correct = predicted == example["label"]
        correct += int(is_correct)
        predictions.append(
            {
                "text": example["text"],
                "expected": example["label"],
                "predicted": predicted,
                "correct": is_correct,
                "error": error,
            }
        )

    total = len(test_data)
    return {
        "total_examples": total,
        "correct_predictions": correct,
        "accuracy": correct / total if total else 0.0,
        "errors": errors,
        "predictions": predictions,
    }


def print_report(title, result):
    """Print accuracy and per-example predictions for one model."""
    print(f"\n{title}")
    print(f"Accuracy: {result['accuracy']:.0%} ", end="")
    print(f"({result['correct_predictions']}/{result['total_examples']})")
    for item in result["predictions"]:
        mark = "OK " if item["correct"] else "BAD"
        print(f"  [{mark}] expected={item['expected']:<15} "
              f"predicted={item['predicted']!s:<15} {item['text']}")
    if result["errors"]:
        print(f"  Warning: {result['errors']} example(s) raised errors.")


def main():
    """Evaluate the base model and the fine-tuned adapter on the test set."""
    test_data = load_dataset(config.TEST_PATH)

    tokenizer = load_tokenizer(config.MODEL_NAME)
    base_model = load_base_model(config.MODEL_NAME)
    base_model.eval()
    print_report("Base Model", evaluate_model(base_model, tokenizer, test_data))

    model, tokenizer = load_finetuned_model(config.MODEL_NAME, config.OUTPUT_DIR)
    print_report("Fine-Tuned Model", evaluate_model(model, tokenizer, test_data))


if __name__ == "__main__":
    main()

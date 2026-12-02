"""Training pipeline for the LoRA adapter."""

from pathlib import Path

from . import config
from .data import load_dataset, tokenize_dataset
from .model import load_base_model, load_tokenizer, prepare_model_for_training


def create_trainer(model, tokenizer, train_dataset, training_config):
    """Create a Hugging Face Trainer for the prepared dataset."""
    from transformers import Trainer, TrainingArguments

    args = TrainingArguments(
        output_dir=training_config["output_dir"],
        num_train_epochs=training_config["num_epochs"],
        learning_rate=training_config["learning_rate"],
        per_device_train_batch_size=training_config.get("batch_size", 2),
        seed=training_config.get("seed", 42),
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        use_cpu=True,
    )
    return Trainer(model=model, args=args, train_dataset=train_dataset)


def train_model():
    """Load data, prepare a LoRA model, train it, and save the adapter."""
    training_config = config.get_training_config()
    model_name = training_config["model_name"]

    tokenizer = load_tokenizer(model_name)
    model = prepare_model_for_training(load_base_model(model_name))
    train_data = load_dataset(training_config["train_path"])
    train_dataset = tokenize_dataset(
        train_data, tokenizer, max_length=training_config["max_length"]
    )

    trainer = create_trainer(model, tokenizer, train_dataset, training_config)
    trainer.train()
    output_dir = save_model(trainer.model, training_config["output_dir"], tokenizer)
    print(f"Saved LoRA adapter to {output_dir}")
    return output_dir


def save_model(model, output_dir, tokenizer=None):
    """Save the trained adapter and tokenizer artifacts."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path))
    if tokenizer is not None:
        tokenizer.save_pretrained(str(path))
    return str(path)


if __name__ == "__main__":
    train_model()

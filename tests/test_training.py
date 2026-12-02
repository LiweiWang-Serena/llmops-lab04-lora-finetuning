import sys
from types import SimpleNamespace

from src.train import create_trainer, save_model


def test_create_trainer_returns_trainer_like_object(monkeypatch):
    class FakeTrainer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    # A SimpleNamespace keeps the lambda a plain function. Stored on a class, it
    # would become a bound method and receive the instance as an extra argument.
    fake_transformers = SimpleNamespace(
        Trainer=FakeTrainer,
        TrainingArguments=lambda **kwargs: kwargs,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    trainer = create_trainer("model", "tokenizer", ["example"], {
        "output_dir": "artifacts/model",
        "num_epochs": 1,
        "learning_rate": 0.001,
    })

    assert trainer is not None
    assert trainer.kwargs["model"] == "model"
    assert trainer.kwargs["train_dataset"] == ["example"]
    assert trainer.kwargs["args"]["output_dir"] == "artifacts/model"
    assert trainer.kwargs["args"]["num_train_epochs"] == 1
    assert trainer.kwargs["args"]["learning_rate"] == 0.001


def test_save_model_writes_adapter_artifacts(tmp_path):
    class FakeModel:
        def save_pretrained(self, path):
            self.path = path

    class FakeTokenizer:
        def save_pretrained(self, path):
            self.path = path

    model = FakeModel()
    tokenizer = FakeTokenizer()
    result = save_model(model, tmp_path, tokenizer)

    assert result == str(tmp_path)
    assert model.path == str(tmp_path)
    assert tokenizer.path == str(tmp_path)

# LLMOps Assignment 2: ModelOps

Assignment 2 builds on PromptOps from Assignment 1 by adapting a lightweight Hugging Face language model with parameter-efficient LoRA fine-tuning.

## Objective

You will build the workflow:

```text
Dataset -> Prepare -> Tokenize -> Fine-Tune -> Save Model -> Evaluate -> Compare
```

The task is software issue classification using a small labeled dataset. The instructor-selected starter model is configured as `sshleifer/tiny-gpt2` in `src/config.py`. Do not replace it unless instructed.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

## Test-Driven Workflow

Start by running the tests. The starter repository intentionally contains real failing tests because many functions contain `# TODO: STUDENT IMPLEMENT` placeholders.

```bash
make test
```

Then:

1. Read each failing test.
2. Find the associated TODO in `src/`.
3. Ask GitHub Copilot to explain or implement the missing behavior.
4. Implement and review the code.
5. Run `make test` again.
6. Run linting and the complete check.

Unit tests use small fakes and mocks where possible. They should not download a model or perform a training run.

## Required Commands

```bash
make install
make test
make lint
make check
make train
make evaluate
```

Run `make check` before submitting. All tests and Ruff checks must pass.

## Assignment Tasks

Complete the TODOs in:

- `src/config.py`: return training settings.
- `src/data.py`: load, validate, and tokenize examples.
- `src/model.py`: load the model and tokenizer, configure PEFT/LoRA, and prepare the model.
- `src/train.py`: create a Trainer, run training, and save adapter artifacts.
- `src/evaluate.py`: load the adapter, predict labels, and calculate evaluation results.
- `tests/`: complete or improve the tests marked with TODOs as part of your engineering work.

Use LoRA/PEFT rather than full-model fine-tuning. Keep the dataset and training settings small enough for modest hardware.

## Evaluation Report

Results on the 6 test examples (`make train` with 1 epoch, then `make evaluate`):

    Base Model
    Accuracy: 0%

    Fine-Tuned Model
    Accuracy: 0%

1. **Did fine-tuning improve the results?** No. Both models scored 0% (0/6), and their predictions were identical. Training loss stayed at about 10.82 for all three steps, which equals ln(50,257), the loss of guessing uniformly over GPT-2's vocabulary, so the adapter learned nothing measurable.
2. **Which examples were difficult?** All of them. The model never generated a label word: it answered "stairs" for four examples and "factors" for the authentication and database examples, so its output depended on the wording rather than the category.
3. **What effect did the training data have?** No measurable effect. Six examples (one per label) and one epoch gave only three optimizer steps, and the LoRA adapter trained just 128 parameters (0.12% of 102,842). That is far too little signal for a model with no prior knowledge of the task.
4. **What would I change in the dataset?** Add many more examples per label (dozens rather than one), vary the wording and length, keep the classes balanced, and hold out a validation set. I would also add borderline cases, such as performance versus database issues, so the evaluation shows which labels the model confuses.
5. **What are the limitations of this experiment?** `sshleifer/tiny-gpt2` is a 2.5 MB test model whose predictions are close to random, so this setup cannot show whether LoRA helps. The test set has only six examples (each one is about 17 percentage points), there was a single short training run, and predictions come from parsing free-form generated text.nd the ModelOps workflow, not to achieve a particular accuracy target.

## Copilot Policy

GitHub Copilot may help explain Hugging Face, datasets, PEFT/LoRA, Trainer, test failures, and Ruff errors. You remain responsible for reviewing, understanding, and validating the generated code.

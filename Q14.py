"""Learning-rate and epoch tuning for the Q14 toy language model."""

import optuna
import torch
from pathlib import Path
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
from math import log
import random

from Q11 import DEVICE, LanguageModel, train
from Q12 import evaluate_language_model
from Q13 import generate_text

from data import load_toy, gen_sentence, t


def load_test_text(c2i, length, seed):
    """Toy text from a seed that load_toy uses for neither its training nor its validation text."""
    random.seed(seed)
    text = ""
    while len(text) < length:
        text += gen_sentence() + " . "
    return t(c2i[character] for character in text)


def tune_learning_rate(
    train_data,
    val_data,
    vocab_size,
    batch_size,
    context_size,
    *,
    steps_per_epoch=500,
    max_epochs=10,
    validation_batches=200,
    warmup_steps=100,
):
    """Compare learning rates and choose the epoch with the lowest validation loss."""
    if steps_per_epoch < 1 or max_epochs < 1:
        raise ValueError("steps_per_epoch and max_epochs must be positive")
    learning_rates = [0.0003, 0.001, 0.003]
    train_data = train_data.to(DEVICE)
    val_data = val_data.to(DEVICE)

    def objective(trial):
        learning_rate = trial.suggest_categorical("lr", learning_rates)

        # Start each trial with the same weights and training randomness
        torch.manual_seed(0)
        model = LanguageModel(vocab_size, context_size=context_size).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        validation_losses = []
        with SummaryWriter(f"runs/q14/tuning/lr_{learning_rate:g}") as writer:
            for epoch in range(1, max_epochs + 1):
                # Keep training the same model so earlier epochs also serve as checkpoints
                train(
                    model,
                    optimizer,
                    train_data,
                    batch_size,
                    context_size,
                    steps=steps_per_epoch,
                    warmup_steps=warmup_steps,
                    start_step=(epoch - 1) * steps_per_epoch,
                )

                # Compare the same validation slices without resetting training randomness
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(1)
                    val_loss = evaluate_language_model(
                        model,
                        val_data,
                        batch_size,
                        context_size,
                        num_samples=validation_batches,
                    )

                validation_losses.append(val_loss)
                trial.report(val_loss, step=epoch)
                writer.add_scalar("validation/bits_per_character", val_loss, epoch)
                writer.flush()

        # If two epochs tie, min keeps the earlier one.
        best_epoch, best_loss = min(
            enumerate(validation_losses, start=1), key=lambda point: point[1]
        )
        trial.set_user_attr("best_epoch", best_epoch)
        return best_loss

    # Try each rate once and compare its best validation checkpoint.
    sampler = optuna.samplers.GridSampler({"lr": learning_rates}, seed=0)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=len(learning_rates))
    return study


if __name__ == "__main__":
    (train_data, val_data), (i2c, c2i) = load_toy(final=False, ntrain=10000000, ntest=4000000)

    train_data, val_data = train_data.to(DEVICE), val_data.to(DEVICE)
    vocab_size = len(i2c)

    # same batch size as Q12, so its tuned learning rate applies here
    batch_size = 16
    context_size = 256

    # 625 batches of 16 = 10 000 validation samples
    validation_batches = 625
    warmup_steps = 100
    temperature = 1.0
    seed_length = 16
    predicted_str_len = 128

    # An epoch here is a fixed number of batches sampled from the toy text
    steps_per_epoch = 500
    max_epochs = 10

    study = tune_learning_rate(
        train_data,
        val_data,
        vocab_size,
        batch_size,
        context_size,
        steps_per_epoch=steps_per_epoch,
        max_epochs=max_epochs,
        warmup_steps=warmup_steps,
    )

    learning_rate = study.best_params["lr"]
    epochs = study.best_trial.user_attrs["best_epoch"]
    print(
        f"Selected learning rate {learning_rate:g} and {epochs} epochs "
        f"({epochs * steps_per_epoch} batches), validation loss {study.best_value:.4f} bits/character"
    )

    torch.manual_seed(0)
    model = LanguageModel(vocab_size=vocab_size, context_size=context_size).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    results_dir = Path(__file__).resolve().parent / "results" / "q14"
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    log_dir = Path(__file__).resolve().parent / "runs" / "q14" / "full" / timestamp

    with SummaryWriter(log_dir) as writer:
        for epoch in range(epochs):
            start_step = epoch * steps_per_epoch
            batch_losses, _ = train(
                model,
                optimizer,
                train_data,
                batch_size,
                context_size,
                steps=steps_per_epoch,
                warmup_steps=warmup_steps,
                start_step=start_step,
            )

            for step, loss in enumerate(batch_losses, start=start_step + 1):
                writer.add_scalar("loss/train_bits_per_character", loss / log(2), step)

            writer.flush()

    # seed 0 makes the training text and seed 1 the validation text
    test_data = load_test_text(c2i, 4_000_000, seed=2).to(DEVICE)
    for name, data in [("validation", val_data), ("test", test_data)]:
        torch.manual_seed(1)
        loss = evaluate_language_model(model, data, batch_size, context_size, num_samples=validation_batches)
        print(f"Final {name} loss: {loss:.4f} bits/character")

    torch.save(model.state_dict(), Path(__file__).resolve().parent / "q14")


    # write some text:
    generated_text = generate_text(model, val_data, i2c, seed_length, predicted_str_len, temperature)
    print(f"Generated text after training: {generated_text}")

    samples_path = results_dir / f"generated_text_{timestamp}.txt"
    samples_path.write_text(generated_text, encoding="utf-8")
    print(f"Saving generated text to {samples_path}")

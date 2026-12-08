import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from tqdm import trange

from Q10 import get_batch
from Q11 import DEVICE, LanguageModel, train
from data import load_toy


@torch.no_grad()
def evaluate_language_model(model, data, batch_size, context_size, num_samples):
    model.eval()
    loss_function = nn.CrossEntropyLoss()

    total_loss = 0
    progress = trange(num_samples, desc="Validation", unit="batch")
    for batch_number, _ in enumerate(progress, start=1):
        batch = get_batch(data, batch_size, context_size + 1)
        x = batch[:, :-1]
        y = batch[:, -1]

        predictions = model(x)
        last_predictions = predictions[:, -1, :]

        batch_loss = loss_function(last_predictions, y) / math.log(2)
        total_loss += batch_loss.item()
        progress.set_postfix(bits_per_char=f"{total_loss / batch_number:.3f}", refresh=False)

    return total_loss / num_samples


def tune_learning_rate(
        train_data, val_data, vocab_size, batch_size, context_size, steps
):
    learning_rates = (0.0003, 0.001, 0.003)
    best_model = None
    best_learning_rate = None
    best_loss = math.inf

    for learning_rate in learning_rates:
        # give each trial the same starting weights and training batches
        torch.manual_seed(0)
        model = LanguageModel(vocab_size=vocab_size, context_size=context_size).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        train(model, optimizer, train_data, batch_size, context_size, steps)

        # compare all trials on the same randomly sampled validation slices;
        # 200 batches keep the noise below the gaps between learning rates
        torch.manual_seed(1)
        validation_loss = evaluate_language_model(
            model, val_data, batch_size, context_size, num_samples=200
        )
        print(
            f"Learning rate {learning_rate:g}: {validation_loss:.4f} bits per character"
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_learning_rate = learning_rate
            best_model = model

    if best_model is None:
        raise RuntimeError("No learning rate produced a finite validation loss.")

    return best_model, best_learning_rate


if __name__ == "__main__":
    (train_data, val_data), (i2c, c2i) = load_toy(final=False)
    train_data, val_data = train_data.to(DEVICE), val_data.to(DEVICE)
    vocab_size = len(i2c)
    # the GPU processes about 150 slices per second at batch 16, 32 or 64, so 16 is the largest batch that still pays off
    batch_size = 16
    context_size = 256
    training_steps = 500
    validation_batches = 1000
    print(f"batch {batch_size}, context {context_size}, {training_steps} steps per learning rate, "
          f"{validation_batches} validation batches, emb 300, 6 heads, 6 blocks, dropout 0.1, on {DEVICE}")

    trained_model, learning_rate = tune_learning_rate(
        train_data, val_data, vocab_size, batch_size, context_size, training_steps
    )
    print(f"Selected learning rate: {learning_rate:g}")

    # recreate the starting model and evaluate both models on the same slices.
    torch.manual_seed(0)
    untrained_model = LanguageModel(vocab_size=vocab_size, context_size=context_size).to(DEVICE)
    torch.manual_seed(2)
    average_loss_before_training = evaluate_language_model(
        untrained_model, val_data, batch_size, context_size, validation_batches
    )
    print(f"Before: {average_loss_before_training:.4f} bits per character")

    torch.manual_seed(2)
    average_loss_after_training = evaluate_language_model(
        trained_model, val_data, batch_size, context_size, validation_batches
    )
    print(f"After: {average_loss_after_training:.4f} bits per character")

    plot_dir = Path(__file__).resolve().parent / "plots"
    plot_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        ["Before training", "After training"],
        [average_loss_before_training, average_loss_after_training],
        color=["tab:blue", "tab:orange"],
    )
    ax.set_title("Q12 validation loss")
    ax.set_ylabel("Loss (bits per character)")
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.margins(y=0.15)
    fig.tight_layout()
    fig.savefig(plot_dir / "Q12_validation_loss.png", dpi=150)
    plt.close(fig)

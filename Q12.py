import torch
from torch import nn
import matplotlib.pyplot as plt
from functools import partial
from pathlib import Path
import math

from data import load_toy
from Q6 import FullSelfAttention
from Q10 import get_batch
from Q11 import LanguageModel, train

@torch.no_grad()
def evaluate_language_model(model, data, batch_size, context_size, num_samples):
    model.eval()
    loss_function = nn.CrossEntropyLoss()

    total_loss = 0
    for i in range(num_samples):
        batch = get_batch(data, batch_size, context_size + 1)
        x = batch[:, :-1]
        y = batch[:, -1]

        predictions = model(x)
        last_predictions = predictions[:, -1, :]

        batch_loss = loss_function(last_predictions, y) / math.log(2)
        total_loss += batch_loss.item()

    return total_loss / num_samples


if __name__ == "__main__":
    torch.manual_seed(0)
    (train_data, val_data), (i2c, c2i) = load_toy(final=False)
    vocab_size = len(i2c)
    model = LanguageModel(vocab_size=vocab_size)

    average_loss_before_training = evaluate_language_model(
        model, val_data, 4, 256, 1000
    )
    print(
        f"before: {average_loss_before_training}"
    )

    losses = train(
        model, train_data, batch_size=4, context_size=256, steps=100, lr=0.001
    )

    average_loss_after_training = evaluate_language_model(model, val_data, 4, 256, 1000)

    print(
        f"After: {average_loss_after_training}"
    )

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

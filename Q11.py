from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from tqdm import trange

from Q10 import get_batch
from Q6 import FullSelfAttention
from Q9 import TransformerBlock
from data import load_toy

# a GPU trains this model several times faster; on an M3 Pro the Apple GPU (mps) is about 4x the CPU
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def causal_mask(scaled):
    time = scaled.size(-1)
    rows, cols = torch.triu_indices(time, time, offset=1)
    scaled = scaled.clone()
    scaled[..., rows, cols] = float("-inf")
    return scaled


CausalSelfAttention = partial(FullSelfAttention, mask=causal_mask)


class LanguageModel(nn.Module):

    def __init__(self, vocab_size, emb=300, heads=6, context_size=256, depth=6, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb)
        self.position_embedding = nn.Embedding(context_size, emb)
        blocks = [TransformerBlock(emb, CausalSelfAttention, heads, dropout) for i in range(depth)]
        self.blocks = nn.Sequential(*blocks)
        self.output = nn.Linear(emb, vocab_size)

    def forward(self, x):
        embedded = self.embedding(x)
        time = x.size(1)
        positions = torch.arange(time, device=x.device)
        positions_embedded = self.position_embedding(positions)

        embedded = embedded + positions_embedded
        blocks = self.blocks(embedded)

        output = self.output(blocks)
        return output


def train(
        model, optimizer, data, batch_size, context_size, steps, *, warmup_steps=0, start_step=0
):
    # the caller creates the optimizer, so Adam keeps its state when training continues over several calls
    lr = optimizer.defaults["lr"]

    # cross entropy loss already applies the softmax, hence no need for it later
    # summed over all tokens and divided by their number, so the batch size and context length don't change the scale
    loss_function = nn.CrossEntropyLoss(reduction="sum")

    model.train()

    losses = []
    gradient_norms = []

    progress = trange(steps, desc="Training", unit="batch")
    for step, _ in enumerate(progress, start=start_step + 1):
        batch = get_batch(data, batch_size, context_size + 1)
        x = batch[:, :-1]
        y = batch[:, 1:]

        optimizer.zero_grad()
        predictions = model(x)
        predictions = predictions.reshape(-1, predictions.size(-1))
        y = y.reshape(-1)
        loss = loss_function(predictions, y) / y.numel()
        loss.backward()

        # clip gradients to improve training stability
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1)
        gradient_norms.append(grad_norm.item())

        if warmup_steps > 0:
            fraction = min(step / warmup_steps, 1.0)
            optimizer.param_groups[0]["lr"] = lr * fraction

        optimizer.step()

        losses.append(loss.item())
        progress.set_postfix(loss=f"{losses[-1]:.3f}", refresh=False)

    return losses, gradient_norms


if __name__ == "__main__":
    torch.manual_seed(0)
    (train_data, val_data), (i2c, c2i) = load_toy(final=False)
    train_data = train_data.to(DEVICE)
    vocab_size = len(i2c)
    model = LanguageModel(vocab_size=vocab_size).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    losses, _ = train(
        model,
        optimizer,
        train_data,
        batch_size=16,
        context_size=256,
        steps=100,
    )

    print("Initial loss:", losses[0])
    print("Final loss:", losses[-1])

    plt.plot(losses)
    plt.xlabel("Training step")
    plt.ylabel("Cross-entropy loss")
    plt.title("Q11 - Training loss")
    Path("plots").mkdir(parents=True, exist_ok=True)
    # So the path will exist, currently the plots are in gitignore,
    # we can change that, but when experimenting it can overload
    plt.savefig("plots/Q11_training_loss.png")
    plt.show()

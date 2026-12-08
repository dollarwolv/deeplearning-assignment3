import torch
from torch import nn

from Q4 import run
from Q6 import FullSelfAttention
from data import load_imdb


class TransformerBlock(nn.Module):

    def __init__(self, emb, attention, heads, dropout_rate=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout_rate)

        self.norm1 = nn.LayerNorm(emb)
        self.attention = attention(emb=emb, heads=heads)

        self.norm2 = nn.LayerNorm(emb)
        self.feedforward = nn.Sequential(
            nn.Linear(emb, emb * 4),
            nn.ReLU(),
            nn.Linear(emb * 4, emb))

    def forward(self, x):
        # pre-norm normalization (we need to say this in the report)
        y = self.norm1(x)
        y = self.attention(y)
        x = x + self.dropout(y)

        y = self.norm2(x)
        y = self.feedforward(y)
        return x + self.dropout(y)


def transformer_blocks():
    return nn.Sequential(*[TransformerBlock(300, FullSelfAttention, heads=6) for _ in range(3)])


if __name__ == "__main__":
    torch.set_num_threads(4)
    # the baseline (question 3, mean pool) reaches 0.877 on IMDb; we tune only the learning rate
    for lr in [1e-4, 3e-4, 1e-3]:
        hyperparams = {"seed": 0, "batch_size": 32, "lr": lr, "epochs": 5}
        accuracies = run(load_imdb, "select", hyperparams, f"runs/q9/lr_{lr}", build_attention=transformer_blocks)
        print(f"lr {lr}: best validation accuracy {max(accuracies):.4f}")

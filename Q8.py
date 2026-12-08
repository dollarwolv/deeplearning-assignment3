from pathlib import Path

import pandas as pd
import torch
from torch import nn

from Q2 import Net
from Q4 import VanillaSelfAttentionLayer
from Q5 import search
from data import load_xor

# create_batches cuts every sequence to this length, so no position goes past it
MAX_LENGTH = 256


class PositionEmbedding(nn.Module):

    def __init__(self, emb, max_length):
        super().__init__()
        self.embedding = nn.Embedding(max_length, emb)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device)
        return x + self.embedding(positions)


def positional_attention_model(trial, vocab_size, num_classes):
    return Net(vocab_size, num_classes, "select",
               attention=VanillaSelfAttentionLayer(),
               position_embedding=PositionEmbedding(300, max_length=MAX_LENGTH))


if __name__ == "__main__":
    torch.set_num_threads(1)
    output = Path("results/q8")
    output.mkdir(parents=True, exist_ok=True)

    study = search(load_xor, positional_attention_model, n_trials=30, seed=0, log_dir="runs/q8/load_xor")
    study.trials_dataframe().to_csv(output / "load_xor.csv", index=False)

    # without positions this is the exact model and search Q5 ran on XOR, so we reuse its results
    baseline = pd.read_csv("results/q5/load_xor.csv")["value"].max()
    print(f"without position embeddings (Q5): best validation accuracy {baseline:.4f}")
    print(f"with position embeddings: best validation accuracy {study.best_value:.4f}, {study.best_params}")

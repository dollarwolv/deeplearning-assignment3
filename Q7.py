from pathlib import Path

import torch

from Q2 import Net
from Q4 import run
from Q5 import search
from Q6 import FullSelfAttention
from data import load_imdb, load_imdb_synth, load_xor


def full_attention_model(trial, vocab_size, num_classes):
    return Net(vocab_size, num_classes, "select", attention=FullSelfAttention(300, heads=6))


if __name__ == "__main__":
    torch.set_num_threads(1)
    output = Path("results/q7")
    output.mkdir(parents=True, exist_ok=True)

    for loader in [load_imdb_synth, load_xor]:
        study = search(loader, full_attention_model, n_trials=30, seed=0, log_dir=f"runs/q7/{loader.__name__}")
        study.trials_dataframe().to_csv(output / f"{loader.__name__}.csv", index=False)
        print(f"{loader.__name__}: best validation accuracy {study.best_value:.4f}, {study.best_params}")

    run(load_imdb, "select", {"seed": 0, "batch_size": 32, "lr": 3e-3, "epochs": 5}, "runs/q7",
        build_attention=lambda: FullSelfAttention(300, heads=6))

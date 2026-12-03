import torch
from pathlib import Path
from Q2 import Net
from Q4 import VanillaSelfAttentionLayer
from Q5 import search, simple_attention_model
from data import load_xor

def positional_attention_model(trial, vocab_size, num_classes):
    return Net(vocab_size, num_classes, "select",attention=VanillaSelfAttentionLayer(), positioning=True)

if __name__ == "__main__":
    torch.set_num_threads(1)
    output = Path("results/q8")
    output.mkdir(parents=True, exist_ok=True)

    for model in [simple_attention_model, positional_attention_model]:
        study = search(load_xor, model, n_trials=30, seed=0, log_dir=f"runs/q8/{model.__name__}")
        study.trials_dataframe().to_csv(output / f"{model.__name__}.csv", index=False)
        print(f"{model.__name__}: best validation accuracy {study.best_value:.4f}, {study.best_params}")
from pathlib import Path

from Q2 import Net
from Q6 import FullSelfAttention
from Q5 import search
from data import load_imdb


def full_attention_model(trial, vocab_size, num_classes):
    return Net(vocab_size, num_classes, "select", attention=FullSelfAttention(300, heads=6))

if __name__ =="__main__":
    if __name__ == "__main__":
        output = Path("results/q7")
        output.mkdir(parents=True, exist_ok=True)

        for loader in [load_imdb_synth, load_xor]:
            study = search(loader, simple_attention_model, n_trials=60, seed=0)
            study.trials_dataframe().to_csv(output / f"{loader.__name__}.csv", index=False)
            print(f"{loader.__name__}: best validation accuracy {study.best_value:.4f}, {study.best_params}")


    study = search(load_imdb, full_attention_model, n_trials=20, seed=0, max_epochs=9)

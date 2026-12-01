from dataclasses import dataclass

import numpy as np
import torch
from optuna import Trial

from Q1 import create_batches
from Q2 import Net
from Q3 import train
from Q4 import VanillaSelfAttentionLayer
from data import load_imdb, load_imdb_synth, load_xor
import optuna

BATCH_SIZES = [8, 16, 32, 64, 128]
LEARNING_RATE_RANGE = (1e-4, 3e-2)

@dataclass(frozen=True)
class Config:
    learning_rate: float
    batch_size: int

def optuna_config(trial):
    return Config(learning_rate=trial.suggest_float('learning_rate', *LEARNING_RATE_RANGE, log=True),
                  batch_size=trial.suggest_categorical('batch_size', BATCH_SIZES))



def random_config(generator):
    low, high = np.log([1e-3, 0.3])
    return {"learning_rate": float(np.exp(generator.uniform(low, high))),
            "batch_size": int(generator.choice([32, 64, 128, 256, 512]))}




def search(loader,pool):
    generator = np.random.default_rng(seed)






def run(dataset_loader, pool, hyperparams):
    """run one experiment"""
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = dataset_loader()
    train_batches = create_batches(x_train, y_train, hyperparams['batch_size'], max_length=256)
    val_batches = create_batches(x_val, y_val, hyperparams['batch_size'], max_length=256)
    torch.manual_seed(hyperparams['seed'])
    model = Net(len(i2w), numcls, pool,attention=VanillaSelfAttentionLayer())
    return train(model, (train_batches, val_batches), epochs=hyperparams['epochs'],
                 lr=hyperparams['lr'])



if __name__ == "__main__":
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)
    results = {}
    seeds = range(42,51)
    for seed in seeds:

        for loader in [load_imdb, load_imdb_synth, load_xor]:
            results[loader.__name__] = search(loader, "select")


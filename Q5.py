from pathlib import Path

import optuna
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from Q1 import create_batches
from Q2 import Net
from Q3 import train_epoch, evaluate, log_epoch
from Q4 import VanillaSelfAttentionLayer, run
from data import load_imdb_synth, load_xor, load_imdb

MAX_EPOCHS = 100
BATCH_SIZES = [8, 16, 32, 64, 128]
SOLVED_ACCURACY = 0.99
PATIENCE = 20


def simple_attention_model(trial, vocab_size, num_classes):
    return Net(vocab_size, num_classes, "select", attention=VanillaSelfAttentionLayer())


def make_optimizer(trial, model, lr):
    name = trial.suggest_categorical('optimizer', ['adam', 'adamw', 'sgd'])
    if name == 'sgd':
        return optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    if name == 'adamw':
        return optim.AdamW(model.parameters(), lr=lr)
    return optim.Adam(model.parameters(), lr=lr)


def make_objective(dataset_loader, build_model, log_dir, max_epochs, seed):
    """Load the data once and return the function optuna calls for every trial."""
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = dataset_loader()

    def objective(trial):
        # the range reaches 1e-1 because sgd needs larger steps than adam
        lr = trial.suggest_float('lr', 1e-4, 1e-1, log=True)
        batch_size = trial.suggest_categorical('batch_size', BATCH_SIZES)

        x_batches, y_batches = create_batches(x_train, y_train, batch_size, max_length=256)
        val_batches = create_batches(x_val, y_val, batch_size, max_length=256)

        torch.manual_seed(seed)
        model = build_model(trial, len(i2w), numcls)
        optimizer = make_optimizer(trial, model, lr)

        best_accuracy = 0.0
        epochs_without_improvement = 0
        with SummaryWriter(f"{log_dir}/trial_{trial.number}", flush_secs=10) as writer:
            for epoch in range(1, max_epochs + 1):
                train_loss = train_epoch(model, optimizer, x_batches, y_batches)
                accuracy = evaluate(model, val_batches)
                log_epoch(writer, epoch, train_loss, accuracy)

                # I added patience (we need to state in the report) because it took wayyy to long to run one experiment
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1

                if accuracy >= SOLVED_ACCURACY or epochs_without_improvement >= PATIENCE:
                    break

                trial.report(accuracy, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        return best_accuracy

    return objective


def search(dataset_loader, build_model, log_dir, n_trials, seed, max_epochs=MAX_EPOCHS):
    """not successive halving anymore- no pruning at all. it is too time expensive so we just run less trials."""
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.NopPruner())
    study.optimize(make_objective(dataset_loader, build_model, log_dir, max_epochs, seed), n_trials=n_trials)
    return study


if __name__ == "__main__":
    torch.set_num_threads(1)
    output = Path("results/q5")
    output.mkdir(parents=True, exist_ok=True)

    for loader in [load_imdb_synth, load_xor]:
        study = search(loader, simple_attention_model, f"runs/q5/{loader.__name__}", n_trials=30, seed=0)
        study.trials_dataframe().to_csv(output / f"{loader.__name__}.csv", index=False)
        print(f"{loader.__name__}: best validation accuracy {study.best_value:.4f}, {study.best_params}")

    # run imdb with "guessed" tuning from the runs
    run(load_imdb, "select", {"seed": 0, "batch_size": 32, "lr": 3e-3, "epochs": 5}, "runs/q5")
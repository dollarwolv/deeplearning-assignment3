from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

CHANCE_ACCURACY = 0.5
MEAN_POOL_BASELINE_ACCURACY = 0.877


def read_run(run_dir):
    """Return the validation accuracy and train loss per epoch of one run."""
    # a rerun adds a new event file to the same folder, the newest one is the current run
    event_file = sorted(Path(run_dir).glob("events.out.tfevents.*"))[-1]
    events = EventAccumulator(str(event_file))
    events.Reload()

    accuracy = [scalar.value for scalar in events.Scalars("accuracy/validation")]
    loss = [scalar.value for scalar in events.Scalars("loss/train")]
    return accuracy, loss


def read_trials(search_dir):
    """Return the curves of every trial, in trial order."""
    trials = sorted(Path(search_dir).glob("trial_*"), key=lambda trial: int(trial.name.split("_")[1]))
    return {trial.name: read_run(trial) for trial in trials}


def is_search(run_dir):
    return bool(list(Path(run_dir).glob("trial_*")))


def best_accuracy(run_dir):
    """Best validation accuracy of a run, or of all trials for a search."""
    runs = read_trials(run_dir).values() if is_search(run_dir) else [read_run(run_dir)]
    return max(max(accuracy) for accuracy, loss in runs)


def plot_curves(acc_ax, loss_ax, accuracy, loss, **style):
    # pass a marker for runs that can stop after one epoch, a line through one point draws nothing
    epochs = range(1, len(accuracy) + 1)
    acc_ax.plot(epochs, accuracy, **style)
    loss_ax.plot(epochs, loss, **style)


def plot_search(acc_ax, loss_ax, search_dir, label, color):
    """Draw every trial faded and the best one, like optuna picks it, in color on top."""
    trials = read_trials(search_dir)
    for accuracy, loss in trials.values():
        plot_curves(acc_ax, loss_ax, accuracy, loss, color=color, alpha=0.15, linewidth=0.8)

    # max keeps the first of equal values, so ties go to the first trial like in optuna
    best = max(trials, key=lambda name: max(trials[name][0]))
    plot_curves(acc_ax, loss_ax, *trials[best], color=color, marker="o", markersize=3,
                label=f"{label} ({best}, all trials faded)")


def plot(title, run_dirs, output):
    fig, (acc_ax, loss_ax) = plt.subplots(1, 2, figsize=(11, 4))

    for run_dir, color in zip(run_dirs, plt.rcParams["axes.prop_cycle"].by_key()["color"]):
        label = run_dir.removeprefix("runs/")
        if is_search(run_dir):
            plot_search(acc_ax, loss_ax, run_dir, label, color)
        else:
            plot_curves(acc_ax, loss_ax, *read_run(run_dir), color=color, marker="o", markersize=3, label=label)

    acc_ax.axhline(CHANCE_ACCURACY, color="black", linestyle="--", linewidth=0.8, label="chance")
    # the top sits a bit above 1 so runs that solve the task are not hidden by the frame
    acc_ax.set(xlabel="epoch", ylabel="validation accuracy", ylim=(0.4, 1.02))
    # diverging trials reach a loss above 2 and would squash the curves that matter
    loss_ax.set(xlabel="epoch", ylabel="train loss", ylim=(0, 1.2))
    for ax in (acc_ax, loss_ax):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    acc_ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    print(f"saved {output}")


def plot_learning_rates(output):
    fig, (acc_ax, loss_ax) = plt.subplots(1, 2, figsize=(10, 3.5))

    for lr in ["0.0001", "0.0003", "0.001"]:
        accuracy, loss = read_run(f"runs/q9/lr_{lr}/load_imdb_select")
        plot_curves(acc_ax, loss_ax, accuracy, loss, marker="o", markersize=3, label=f"lr {lr}")

    acc_ax.axhline(MEAN_POOL_BASELINE_ACCURACY, color="black", linestyle="--", linewidth=0.8)
    acc_ax.set(xlabel="epoch", ylabel="validation accuracy")
    loss_ax.set(xlabel="epoch", ylabel="train loss")
    for ax in (acc_ax, loss_ax):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    # the left panel has no empty corner for the legend
    loss_ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    print(f"saved {output}")


def read_scalars(run_dir, tag):
    event_file = sorted(Path(run_dir).glob("events.out.tfevents.*"))[-1]
    events = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
    events.Reload()
    return [scalar.value for scalar in events.Scalars(tag)]


def plot_q14(output):
    fig, (tuning_ax, training_ax) = plt.subplots(1, 2, figsize=(10, 3.5))
    for lr in ["0.0003", "0.001", "0.003"]:
        validation_loss = read_scalars(f"runs/q14/tuning/lr_{lr}", "validation/bits_per_character")
        tuning_ax.plot(range(1, len(validation_loss) + 1), validation_loss, marker="o", markersize=3, label=f"lr {lr}")
    tuning_ax.set(xlabel="epoch (500 batches)", ylabel="validation loss (bits per character)")
    tuning_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    tuning_ax.legend()

    full_run = sorted(Path("runs/q14/full").iterdir())[-1]
    training_loss = read_scalars(full_run, "loss/train_bits_per_character")
    training_ax.plot(range(1, len(training_loss) + 1), training_loss)
    training_ax.set(xlabel="batch", ylabel="training loss (bits per character)")

    fig.tight_layout()
    fig.savefig(output, dpi=150)
    print(f"saved {output}")


if __name__ == "__main__":
    output = Path("plots")
    output.mkdir(exist_ok=True)

    comparisons = {
        "xor": ["runs/q5/load_xor"],
        "imdb_synth": ["runs/q5/load_imdb_synth"],
    }
    for name, run_dirs in comparisons.items():
        plot(name, run_dirs, output / f"{name}.png")

    plot_learning_rates(output / "q9_learning_rates.png")
    plot_q14(output / "q14_curves.png")

    table = [
        "runs/q3/load_xor_select", "runs/q5/load_xor", "runs/q7/load_xor",
        "runs/q3/load_imdb_synth_select", "runs/q5/load_imdb_synth", "runs/q7/load_imdb_synth",
        "runs/q3/load_imdb_select", "runs/q5/load_imdb_select", "runs/q7/load_imdb_select",
    ]
    for run_dir in table:
        if not Path(run_dir).exists():
            print(f"{run_dir}: not run yet")
            continue
        print(f"{run_dir}: best validation accuracy {best_accuracy(run_dir):.4f}")

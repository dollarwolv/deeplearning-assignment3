import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from Q1 import create_batches
from Q2 import Net
from data import load_imdb, load_imdb_synth, load_xor


def train_epoch(model, optimizer, x_batches, y_batches):
    """Run one pass over the training batches and return the average loss."""
    model.train()
    total_loss = 0.0
    for x_batch, y_batch in zip(x_batches, y_batches):
        optimizer.zero_grad()
        output = model(x_batch)

        loss = F.cross_entropy(output, y_batch)

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(x_batches)


def log_epoch(writer, epoch, train_loss, validation_accuracy):
    writer.add_scalar("loss/train", train_loss, epoch)
    writer.add_scalar("accuracy/validation", validation_accuracy, epoch)


def train(model, data, epochs, lr, writer):
    """Train the model and return per epoch accuracy."""
    (x_batches, y_batches), validation_batches = data

    optimizer = optim.Adam(model.parameters(), lr=lr)
    accuracies = []

    for epoch in range(epochs):
        train_loss = train_epoch(model, optimizer, x_batches, y_batches)
        accuracies.append(evaluate(model, validation_batches))
        log_epoch(writer, epoch + 1, train_loss, accuracies[-1])
        print(f'[{epoch + 1}] loss: {train_loss:.3f}  validation accuracy: {accuracies[-1]:.4f}')

    return accuracies


def evaluate(model, batches):
    x_batches, y_batches = batches
    correct = 0
    total = 0

    model.eval()
    with torch.no_grad():
        for x_batch, y_batch in zip(x_batches, y_batches):
            outputs = model(x_batch)

            _, predicted = torch.max(outputs, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()

    return correct / total


def run(dataset_loader, pool, hyperparams):
    """run one experiment"""
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = dataset_loader()
    train_batches = create_batches(x_train, y_train, hyperparams['batch_size'])
    val_batches = create_batches(x_val, y_val, hyperparams['batch_size'])
    torch.manual_seed(hyperparams['seed'])
    model = Net(len(i2w), numcls, pool)
    with SummaryWriter(f"runs/q3/{dataset_loader.__name__}_{pool}", flush_secs=10) as writer:
        return train(model, (train_batches, val_batches), epochs=hyperparams['epochs'],
                     lr=hyperparams['lr'], writer=writer)


if __name__ == "__main__":
    results = {}
    hyperparams = {"seed": 0, "batch_size": 128, "lr": 1e-3, "epochs": 5}
    for loader in [load_imdb, load_imdb_synth, load_xor]:
        for pool in ["mean", "max", "select"]:
            results[loader.__name__, pool] = run(loader, pool, hyperparams)

import torch
import torch.nn.functional as F
import torch.optim as optim

from Q1 import create_batches
from Q2 import Net
from data import load_imdb, load_imdb_synth, load_xor


def train_epoch(model, optimizer, x_batches, y_batches):
    """Run one iteration over on batch"""
    model.train()
    running_loss = 0.0
    for i, (x_batch, y_batch) in enumerate(zip(x_batches, y_batches)):
        optimizer.zero_grad()
        output = model(x_batch)

        loss = F.cross_entropy(output, y_batch)

        loss.backward()
        optimizer.step()

        # print statistics
        running_loss += loss.item()
        if i % 10 == 9:  # print every 10 mini-batches
            print(f'[{i + 1:5d}] loss: {running_loss / 10:.3f}')
            running_loss = 0.0


def train(model, data, epochs, lr):
    """Train the model and return per epoch accuracy."""
    (x_batches, y_batches), validation_batches = data

    optimizer = optim.Adam(model.parameters(), lr=lr)
    accuracies = []

    for epoch in range(epochs):
        train_epoch(model, optimizer, x_batches, y_batches)

        accuracies.append(evaluate(model, validation_batches))
        print(f'[{epoch + 1}] validation accuracy: {accuracies[-1]:.4f}')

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
    return train(model, (train_batches, val_batches), epochs=hyperparams['epochs'],
                 lr=hyperparams['lr'])


if __name__ == "__main__":
    results = {}
    hyperparams = {"seed": 0, "batch_size": 128, "lr": 1e-3, "epochs": 5}
    for loader in [load_imdb, load_imdb_synth, load_xor]:
        for pool in ["mean", "max", "select"]:
            results[loader.__name__, pool] = run(loader, pool, hyperparams)

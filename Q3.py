import torch
import torch.nn.functional as F
import torch.optim as optim
from torchgen import model

from data import load_imdb, load_imdb_synth, load_xor
from Q1 import create_batches
from Q2 import Net


def train(model, data, epochs, lr, seed):
    """Train the model and return per epoch accuracy."""
    torch.manual_seed(seed)
    (x_batches, y_batches), validation_batches = data

    optimizer = optim.Adam(model.parameters(), lr=lr)
    running_loss = 0.0
    accuracies = []

    for epoch in range(epochs):
        model.train()
        for i, (x_batch, y_batch) in enumerate(zip(x_batches, y_batches)):
            optimizer.zero_grad()
            output = model(x_batch)

            loss = F.cross_entropy(output, y_batch)

            loss.backward()
            optimizer.step()

            # print statistics
            running_loss += loss.item()
            if i % 10 == 9:    # print every 10 mini-batches
                print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 10:.3f}')
                running_loss = 0.0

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
                 lr=hyperparams['lr'], seed=hyperparams['seed'])


    pass



if __name__ == "__main__":
    # IMDb
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)

    x_batches, y_batches = create_batches(x_train, y_train)
    x_val_batches, y_val_batches = create_batches(x_val, y_val)

    imdb_net = Net(len(i2w), numcls, "mean")
    a = train(imdb_net, ((x_batches, y_batches), (x_val_batches, y_val_batches)), epochs=5, lr=1e-3, seed=0)

    hyperparams = {"seed" : 0,"batch_size":  128,"lr":1e-3,"epochs":5}
    b = run(load_imdb,"mean",hyperparams)

    # IMDb-synth
    (synth_x_train, synth_y_train), (synth_x_test, synth_y_test), (i2w, w2i), numcls = load_imdb_synth()

    synth_x_batches, synth_y_batches = create_batches(synth_x_train, synth_y_train)
    synth_x_val_batches, synth_y_val_batches = create_batches(synth_x_test, synth_y_test)

    synth_net = Net(len(i2w), numcls, "mean")
    train(synth_net, ((synth_x_batches, synth_y_batches), (synth_x_val_batches, synth_y_val_batches)), epochs=5, lr=1e-3, seed=0)

    # XOR
    (xor_x_train, xor_y_train), (xor_x_test, xor_y_test), (i2w, w2i), numcls = load_xor()

    xor_x_batches, xor_y_batches = create_batches(xor_x_train, xor_y_train)
    xor_x_val_batches, xor_y_val_batches = create_batches(xor_x_test, xor_y_test)

    xor_net = Net(len(i2w), numcls, "mean")
    train(xor_net, ((xor_x_batches, xor_y_batches), (xor_x_val_batches, xor_y_val_batches)), epochs=5, lr=1e-3, seed=0)

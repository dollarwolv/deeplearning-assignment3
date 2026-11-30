import torch
import torch.nn.functional as F
import torch.optim as optim

from data import load_imdb, load_imdb_synth, load_xor
from Q1 import create_batches
from Q2 import Net


if __name__ == "__main__":
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)

    x_batches, y_batches = create_batches(x_train, y_train)
    x_val_batches, y_val_batches = create_batches(x_val, y_val)

    # IMDb
    net = Net()
    optimizer = optim.Adam(net.parameters())
    running_loss = 0.0

    net.train()
    for epoch in range(5):
        for i, (x_batch, y_batch) in enumerate(zip(x_batches, y_batches)):
            optimizer.zero_grad()
            output = net(x_batch)

            loss = F.cross_entropy(output, y_batch)

            loss.backward()
            optimizer.step()

            # print statistics
            running_loss += loss.item()
            if i % 10 == 9:    # print every 10 mini-batches
                print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 10:.3f}')
                running_loss = 0.0

    correct = 0
    total = 0

    net.eval()
    with torch.no_grad():
        for x_batch, y_batch in zip(x_val_batches, y_val_batches):
            outputs = net(x_batch)

            _, predicted = torch.max(outputs, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()

    print(f'Accuracy of the network on the 5000 validation reviews: {100 * correct // total} %')

    # IMDb-synth
    net_synth = Net()

    optimizer = optim.Adam(net_synth.parameters())
    running_loss = 0.0

    (synth_x_train, synth_y_train), (synth_x_test, synth_y_test), (i2w, w2i), numcls = load_imdb_synth()

    synth_x_batches, synth_y_batches = create_batches(synth_x_train, synth_y_train)
    synth_x_val_batches, synth_y_val_batches = create_batches(synth_x_test, synth_y_test)

    net_synth.train()
    for epoch in range(5):
        for i, (x_batch, y_batch) in enumerate(zip(synth_x_batches, synth_y_batches)):
            optimizer.zero_grad()
            output = net_synth(x_batch)

            loss = F.cross_entropy(output, y_batch)

            loss.backward()
            optimizer.step()

            # print statistics
            running_loss += loss.item()
            if i % 10 == 9:    # print every 10 mini-batches
                print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 10:.3f}')
                running_loss = 0.0

    correct = 0
    total = 0

    net_synth.eval()
    with torch.no_grad():
        for x_batch, y_batch in zip(synth_x_val_batches, synth_y_val_batches):
            outputs = net_synth(x_batch)

            _, predicted = torch.max(outputs, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()

    print(f'Accuracy of the network on the 5000 validation reviews: {100 * correct // total} %')

    # XOR
    net_xor = Net()

    optimizer = optim.Adam(net_xor.parameters())
    running_loss = 0.0

    (xor_x_train, xor_y_train), (xor_x_test, xor_y_test), (i2w, w2i), numcls = load_xor()

    xor_x_batches, xor_y_batches = create_batches(xor_x_train, xor_y_train)
    xor_x_val_batches, xor_y_val_batches = create_batches(xor_x_test, xor_y_test)

    net_xor.train()
    for epoch in range(5):
        for i, (x_batch, y_batch) in enumerate(zip(xor_x_batches, xor_y_batches)):
            optimizer.zero_grad()
            output = net_xor(x_batch)

            loss = F.cross_entropy(output, y_batch)

            loss.backward()
            optimizer.step()

            # print statistics
            running_loss += loss.item()
            if i % 10 == 9:    # print every 10 mini-batches
                print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 10:.3f}')
                running_loss = 0.0

    correct = 0
    total = 0

    net_xor.eval()
    with torch.no_grad():
        for x_batch, y_batch in zip(xor_x_val_batches, xor_y_val_batches):
            outputs = net_xor(x_batch)

            _, predicted = torch.max(outputs, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()

    print(f'Accuracy of the network on the 5000 validation reviews: {100 * correct // total} %')

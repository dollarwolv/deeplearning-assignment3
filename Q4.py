import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from Q1 import create_batches
from Q2 import Net
from Q3 import train
from data import load_imdb


class VanillaSelfAttentionLayer(nn.Module):

    @staticmethod
    def forward(x):
        gram_matrix = x @ x.transpose(1, 2)
        normalise = torch.softmax(gram_matrix, dim=-1)
        return normalise @ x


def run(dataset_loader, pool, hyperparams,q_num, attention = VanillaSelfAttentionLayer()):
    """run one experiment"""
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = dataset_loader()
    train_batches = create_batches(x_train, y_train, hyperparams['batch_size'], max_length=256)
    val_batches = create_batches(x_val, y_val, hyperparams['batch_size'], max_length=256)
    torch.manual_seed(hyperparams['seed'])
    model = Net(len(i2w), numcls, pool, attention=attention)
    with SummaryWriter(f"runs/{q_num}/{dataset_loader.__name__}_{pool}", flush_secs=10) as writer:
        return train(model, (train_batches, val_batches), epochs=hyperparams['epochs'],
                     lr=hyperparams['lr'], writer=writer)


if __name__ == "__main__":
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)
    hyperparams = {"seed": 0, "batch_size": 128, "lr": 1e-3, "epochs": 1}  # one epoch only to show e2e functionality
    run(load_imdb, "max", hyperparams,"q4")

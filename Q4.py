import torch
from torch import nn

from Q2 import Net
from data import load_imdb


class  SelfAttentionLayer(nn.Module):

    @staticmethod
    def forward(x):
        gram_matrix = x @ x.transpose(1,2)
        normalise = torch.softmax(gram_matrix, dim = -1)
        return normalise @ x


if __name__=="__main__":
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)

    net = Net(len(i2w), numcls, "max", attention=SelfAttentionLayer())


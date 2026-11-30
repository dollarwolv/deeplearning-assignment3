import torch
import torch.nn as nn

from data import load_imdb

(x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)

# find size of the embedding space
flat_list = [
    item
    for inner in x_train
    for item in inner
]

num_embeddings = max(flat_list)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings + 1, embedding_dim=300)
        self.linear = nn.Linear(300, 2)

    def forward(self, x):
        # batch of words -> embedding layer
        embedded = self.embedding(x)

        # embedding layer -> max pooled along time dimension
        maxpooled = torch.max(embedded, 1).values
        meaned = torch.mean(embedded, 1)
        selected = embedded[:, 0, :]

        # outputs = logits
        logits = self.linear(meaned)

        return logits


if __name__ == "__main__":
    print(num_embeddings)

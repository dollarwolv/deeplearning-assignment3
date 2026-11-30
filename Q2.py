import torch
import torch.nn as nn

from data import load_imdb



class Net(nn.Module):
    def __init__(self, vocab_size, num_classes, pool):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim=300)
        self.linear = nn.Linear(300, num_classes)
        self.pool = pool


    def forward(self, x):
        # batch of words -> embedding layer
        embedded = self.embedding(x)

        # embedding layer -> chosen pool along time dimension

        if self.pool == "mean":
            pool = torch.mean(embedded, 1)
        elif self.pool =="max":
            pool = torch.max(embedded, 1).values
        else: # else select pool
            pool = embedded[:, 0, :]

        # outputs = logits
        logits = self.linear(pool)

        return logits


if __name__ == "__main__":
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)
    num_embeddings = len(i2w)
    net = Net(len(i2w), numcls, "max")
    print(f"Num of embeddings (vocab): {num_embeddings}\n\nNum of classes: {numcls}")

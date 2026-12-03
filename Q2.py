import torch
import torch.nn as nn

from data import load_imdb


class Net(nn.Module):
    def __init__(self, vocab_size, num_classes, pool, attention=nn.Identity(), positioning = False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim=300)
        self.linear = nn.Linear(300, num_classes)
        self.attention = attention
        self.pool = pool
        self.position = positioning #Q8
        
        if self.position:
            self.position_embedding = nn.Embedding(256, 300)

    def forward(self, x):
        # batch of words -> embedding layer
        embedded = self.embedding(x)
        
        #added positional embedding for Q8
        if self.position:
            time = x.size(1)
            positions = torch.arange(time)
            positions_embedded = self.position_embedding(positions)
            embedded = embedded + positions_embedded
                
        attentioned = self.attention(embedded)

        # embedding layer -> chosen pool along time dimension

        if self.pool == "mean":
            pooled = torch.mean(attentioned, 1)
        elif self.pool == "max":
            pooled = torch.max(attentioned, 1).values
        elif self.pool == "select":
            pooled = attentioned[:, 0, :]
        else:
            raise ValueError("Unknown pool selected")
        # outputs = logits
        logits = self.linear(pooled)

        return logits


if __name__ == "__main__":
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)
    num_embeddings = len(i2w)
    net = Net(len(i2w), numcls, "max")
    print(f"Num of embeddings (vocab): {num_embeddings}\n\nNum of classes: {numcls}")

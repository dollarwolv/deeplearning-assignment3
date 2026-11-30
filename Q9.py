from torch import nn


class TransformerBlock(nn.Module):

    def __init__(self, emb, attention, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(emb)
        self.attention = attention(emb = emb, heads = heads)

        self.norm2 = nn.LayerNorm(emb)
        self.linear = nn.Linear(emb, emb)

    def forward(self, x):
        y = self.norm1(x)
        y = self.attention(y)
        x = x + y

        y = self.norm2(x)
        y = self.linear(y)
        return x + y

from torch import nn


class TransformerBlock(nn.Module):

    def __init__(self, emb, attention, heads, dropout_rate = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout_rate)

        self.norm1 = nn.LayerNorm(emb)
        self.attention = attention(emb = emb, heads = heads)

        self.norm2 = nn.LayerNorm(emb)
        self.linear = nn.Linear(emb, emb)

    def forward(self, x):
        # pre-norm normalization (we need to say this in the report)
        y = self.norm1(x)
        y = self.attention(y)
        x = x + self.dropout(y)

        y = self.norm2(x)
        y = self.linear(y)
        return x + self.dropout(y)

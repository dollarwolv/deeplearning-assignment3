import torch
from torch import nn


class FullSelfAttention(nn.Module):

    def __init__(self, emb, heads, mask=None):
        super().__init__()
        self.heads = heads
        self.to_keys = nn.Linear(emb, emb)
        self.to_queries = nn.Linear(emb, emb)
        self.to_values = nn.Linear(emb, emb)
        self.w_o = nn.Linear(emb, emb)
        self.mask = mask

    def forward(self, x):
        batch, time, emb = x.size()
        k = self.to_keys(x)
        q = self.to_queries(x)
        v = self.to_values(x)

        hemb = emb // self.heads

        k = k.view(batch, time, self.heads, hemb)
        q = q.view(batch, time, self.heads, hemb)
        v = v.view(batch, time, self.heads, hemb)

        k = k.transpose(1, 2)
        q = q.transpose(1, 2)
        v = v.transpose(1, 2)

        weights = q @ k.transpose(-2, -1)
        scaled = weights / (hemb ** 0.5)
        if self.mask is not None:
            scaled = self.mask(scaled)
        normalise = torch.softmax(scaled, dim=-1)
        output = (normalise @ v).transpose(1, 2).reshape(batch, time, emb)
        return self.w_o(output)

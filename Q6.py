import torch
from torch import nn


class SelfAttentionLayer(nn.Module):

    def __init__(self,heads):
        self.head = heads


    def _linear_transformation(self):
        nn.Linear()

    def forward(self, x):
        batch, time, emb = x.size()

        k, q, v = self._linear_transformation(x)
        hemb = emb // self.heads

        # reshape
        k = k.view(batch, time, self.heads, hemb)
        q = q.view(batch, time, self.heads, hemb)
        v = v.view(batch, time, self.heads, hemb)

        k = k.transpose(1, 2)
        q = q.transpose(1, 2)
        v = v.transpose(1, 2)

        gram_matrix = x @ x.transpose(1, 2)
        rowsum = gram_matrix.sum(axis = 1)
        scaled = gram_matrix/rowsum
        normalise = torch.softmax(scaled, dim=-1)
        return normalise @ x




class FullSelfAttention(nn.Module):



    def forward(self, x):





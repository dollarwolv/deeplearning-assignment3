import torch
from torch import nn

from data import load_toy
from Q6 import FullSelfAttention
from Q9 import TransformerBlock
from Q10 import get_batch

class CausalSelfAttention(FullSelfAttention):

    def forward(self, x):


        #change forward to be causal but reuse q6
        return self.w_o(output)


class LanguageModel(nn.module):

    def __init__(self,vocab_size, emb=300, heads=6, context_size=256, depth=6, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb)

        pass




    def forward(self, x):
        pass


def train(model, data, batch_size, context_size, steps, lr):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_function = nn.CrossEntropyLoss()
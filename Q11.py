import torch
from torch import nn

from data import load_toy
from Q6 import FullSelfAttention
from Q9 import TransformerBlock
from Q10 import get_batch

class CausalSelfAttention(FullSelfAttention):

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

            rows, cols = torch.triu_indices(time, time, offset=1)

            scaled[...,rows,cols] = float("-inf")

            normalise = torch.softmax(scaled, dim=-1)
            output = (normalise @ v).transpose(1, 2).reshape(batch, time, emb)
            return self.w_o(output)


class LanguageModel(nn.Module):

    def __init__(self,vocab_size, emb=300, heads=6, context_size=256, depth=6, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb)
        self.position_embedding = nn.Embedding(context_size, emb)
        blocks = [TransformerBlock(emb, CausalSelfAttention, heads, dropout) for i in range(depth)]
        self.blocks = nn.Sequential(*blocks)
        self.output = nn.Linear(emb, vocab_size)



    def forward(self, x):
        embedded = self.embedding(x)
        time = x.size(1)
        positions = torch.arange(time)
        positions_embedded = self.position_embedding(positions)

        embedded += positions_embedded
        blocks = self.blocks(embedded)

        output = self.output(blocks)
        return output


def train(model, data, batch_size, context_size, steps, lr):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_function = nn.CrossEntropyLoss()

if __name__ == "__main__":

    model = LanguageModel(vocab_size=40)

    x = torch.randint(0, 40, (2, 10))

    output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
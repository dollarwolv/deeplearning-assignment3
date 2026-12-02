import torch
from data import load_toy

def get_batch(data, b, l):
    "Takes dataset and slices out b instances of length l and returns the batch"

    N = len(data)

    start_indices = torch.randint(0, N - l + 1, (b,)) 
    offsets = torch.arange(l)
    start_indices = start_indices.reshape(b, 1)
    batch = data[start_indices + offsets]

    return batch.long()



if __name__ == "__main__":

    (train, val), (i2c, c2i) = load_toy(final=False)
    
    test_data = torch.arange(20)
    batch = get_batch(test_data, 4, 5)

    print(batch)
    print(batch.shape)
    print(batch.dtype)
    print(batch.requires_grad)
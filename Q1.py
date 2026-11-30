import numpy as np
import matplotlib.pyplot as plt
from itertools import zip_longest

import torch

from data import load_imdb

PAD_VALUE = 0

def create_batches(word_list: list, label_list: list, batch_size: int = 100, max_length = None):
    """Create padded batches of a list."""

    # sort list of reviews by length of the review, from short to long reviews.
    # simultaneousy sort list of labels in the same way. return as list.
    sorted_words, sorted_labels = (
        list(t)
        for t in
        zip(*sorted(zip(word_list, label_list), key = lambda pair: len(pair[0])))
    )

    word_batches = []
    label_batches = []

    for i in range(0, len(sorted_words), batch_size):
        words_slice = sorted_words[i : i + batch_size]
        labels_slice = sorted_labels[i : i + batch_size]

        # pad list and make it np array
        padded = np.array(list(zip_longest(*words_slice, fillvalue=PAD_VALUE))).T
        if max_length:
            padded = padded[:,:max_length]


        # convert np array to tensor and append
        words_batch = torch.tensor(padded, dtype=torch.long)
        labels_batch = torch.tensor(labels_slice)

        word_batches.append(words_batch)
        label_batches.append(labels_batch)

    return word_batches, label_batches


if __name__ == "__main__":
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)

    print([i2w[w] for w in x_train[142]])
    print(f'.pad index: {w2i[".pad"]}')

    print(x_train[0])

    x_batches, y_batches = create_batches(x_train, y_train)
    x_val_batches, y_val_batches = create_batches(x_val, y_val)

"""Sample from the saved Q14 model without retraining it."""

import sys
from pathlib import Path

import torch

from Q11 import DEVICE, LanguageModel
from Q13 import generate_text
from data import load_toy

if __name__ == "__main__":
    model_path, output_path = Path(sys.argv[1]), Path(sys.argv[2])

    # the same call as in Q14.py, so the vocabulary has the same order as during training
    (train_data, val_data), (i2c, c2i) = load_toy(final=False, ntrain=10000000, ntest=4000000)

    model = LanguageModel(vocab_size=len(i2c), context_size=256).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))

    torch.manual_seed(0)
    generated_text = generate_text(model, val_data.to(DEVICE), i2c, seed_length=16, predicted_str_len=128, temperature=1.0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(generated_text, encoding="utf-8")
    print(generated_text)
    print(f"saved {output_path}")

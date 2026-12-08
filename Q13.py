import torch
import torch.distributions as dist
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from datetime import datetime
from functools import partial
from pathlib import Path
import math

from data import load_toy
from Q6 import FullSelfAttention
from Q10 import get_batch
from Q11 import DEVICE, LanguageModel, train
from Q12 import evaluate_language_model


def sample(lnprobs, temperature=1.0):
    """
    Sample an element from a categorical distribution
    :param lnprobs: Outcome logits
    :param temperature: Sampling temperature. 1.0 follows the given
    distribution, 0.0 returns the maximum probability element.
    :return: The index of the sampled element.
    """
    if temperature == 0.0:
        return lnprobs.argmax()

    p = F.softmax(lnprobs / temperature, dim=0)
    cd = dist.Categorical(p)
    return cd.sample()


def generate_text(
    model, data, vocab_lookup, seed_length, predicted_str_len, temperature
):
    model.eval()

    # get one seed text of length seed_length (standard 16 in the assignment)
    seed = get_batch(data, 1, seed_length)

    # build output string from seed
    output_string = "".join(vocab_lookup[t] for t in seed[0].tolist())

    predicted_sequence = seed

    for l in range(predicted_str_len):

        # predict next word in the sequence
        predictions = model(predicted_sequence)
        # can also be solved with last_predictions.squeeze() but this is more informative and debuggable.
        last_predictions = predictions[0, -1, :]

        # get the index of what that word is, then find that word
        predicted_word_idx = sample(last_predictions, temperature)
        predicted_word = vocab_lookup[predicted_word_idx]

        # append to predicted sequence as torch.tensor because model needs it to be a tensor
        predicted_sequence = torch.cat(
            (predicted_sequence, predicted_sequence.new_tensor([[predicted_word_idx]])),
            dim=1,
        )
        output_string += predicted_word

    return output_string


if __name__ == "__main__":
    torch.manual_seed(0)
    (train_data, val_data), (i2c, c2i) = load_toy(final=False)
    train_data, val_data = train_data.to(DEVICE), val_data.to(DEVICE)
    vocab_size = len(i2c)
    # same batch size as Q12, so its tuned learning rate applies here
    batch_size = 16
    context_size = 256
    # 5 checkpoints of 10 000 batches = the 50 000 batches the assignment asks for
    training_steps = 10_000
    # 625 batches of 16 = 10 000 validation samples
    validation_batches = 625
    learning_rate = 0.0001
    warmup_steps = 100
    temperature = 1.0
    seed_length = 16
    predicted_str_len = 64

    model = LanguageModel(vocab_size=vocab_size).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    training_losses = []
    validation_steps = []
    validation_losses = []
    gradient_norms = []

    results_dir = Path(__file__).resolve().parent / "results" / "q13"
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    samples_path = results_dir / f"generated_text_{timestamp}.txt"

    generated_text = generate_text(
        model, val_data, i2c, seed_length, predicted_str_len, temperature
    )
    sample_entry = f"Generated text before training (0 batches)\n{generated_text}\n\n"
    samples_path.write_text(sample_entry, encoding="utf-8")
    print(f"Saving generated text to {samples_path}")
    print(sample_entry, end="")

    for _ in range(5):
        batch_losses, batch_gradient_norms = train(
            model,
            optimizer,
            train_data,
            batch_size,
            context_size,
            training_steps,
            warmup_steps=warmup_steps,
            start_step=len(training_losses), # count earlier batches so warmup doesn't restart at each checkpoint
        )
        training_losses.extend(batch_losses)
        gradient_norms.extend(batch_gradient_norms)
        
        batches_completed = len(training_losses)

        average_log_loss = evaluate_language_model(
            model, val_data, batch_size, context_size, validation_batches
        )

        validation_steps.append(batches_completed)
        validation_losses.append(average_log_loss)

        print(f"Validation loss after {batches_completed} batches: {average_log_loss:.4f} bits per character")
        generated_text = generate_text(
            model, val_data, i2c, seed_length, predicted_str_len, temperature
        )
        sample_entry = f"Generated text after {batches_completed} batches\n{generated_text}\n\n"
        with samples_path.open("a", encoding="utf-8") as samples_file:
            samples_file.write(sample_entry)
        print(sample_entry, end="")

    # convert loss to bits to match the way validation does it
    # and plot training losses
    training_losses_in_bits = [loss / math.log(2) for loss in training_losses]
    plt.plot(
        range(1, len(training_losses) + 1),
        training_losses_in_bits,
        label="Training (all positions)",
    )
    plt.plot(validation_steps, validation_losses, "o-", label="Validation (last position)")
    plt.xlabel("Training batches completed")
    plt.ylabel("Loss (bits per character)")
    plt.title("Q13 - Training and validation loss")
    plt.legend()
    plt.tight_layout()

    plot_dir = Path(__file__).resolve().parent / "plots"
    plot_dir.mkdir(exist_ok=True)
    plt.savefig(plot_dir / "Q13_loss_curves.png", dpi=150)

    # plot gradient norm
    plt.figure()
    plt.plot(range(1, len(gradient_norms) + 1), gradient_norms)
    plt.xlabel("Training batches completed")
    plt.ylabel("Gradient norm before clipping")
    plt.title("Q13 - Gradient norm")
    plt.tight_layout()
    plt.savefig(plot_dir / "Q13_gradient_norms.png", dpi=150)
    plt.show()

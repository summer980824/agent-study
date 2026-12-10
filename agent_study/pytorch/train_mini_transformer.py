from torch import nn
import torch
from torch.utils.data import DataLoader

from agent_study.pytorch.decoder import DecoderOnlyTransformer
from agent_study.pytorch.language_modeling_data import create_next_token_dataset


def train(batches, model, vocab_size, epochs=10):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    loss_history = [0.0] * epochs
    for epoch in range(epochs):
        epoch_loss = 0.0
        token_count = 0

        for inputs, labels in batches:
            logits = model(inputs)
            loss = criterion(
                logits.reshape(-1, vocab_size),
                labels.reshape(-1),
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_token_count = labels.numel()
            epoch_loss += loss.item() * batch_token_count
            token_count += batch_token_count

        if token_count == 0:
            raise ValueError("batches must contain at least one token")

        loss_history[epoch] = epoch_loss / token_count

    return loss_history


def main():
    torch.manual_seed(42)
    tokens = torch.tensor([
        1, 2, 3, 4, 5,
        1, 2, 3, 4, 5,
    ] * 20)

    dataset = create_next_token_dataset(
        tokens,
        seq_len=8,
    )
    batches = DataLoader(dataset, batch_size=2, shuffle=True)
    vocab_size = 6

    model = DecoderOnlyTransformer(
        vocab_size=vocab_size,
        d_model=16,
        num_heads=4,
        d_ff=32,
        num_layers=2,
        max_len=16,
    )
    before = model.lm_head.weight.detach().clone()
    loss_history = train(batches, model, vocab_size)
    after = model.lm_head.weight.detach().clone()
    print(torch.equal(before, after))
    print(f"Loss after epoch 1: {loss_history[0]:.6f}")
    print(f"Final loss: {loss_history[-1]:.6f}")


if __name__ == "__main__":
    main()
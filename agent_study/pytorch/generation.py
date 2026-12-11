import torch


def _get_logits(outputs):
    if isinstance(outputs, torch.Tensor):
        return outputs
    return outputs.logits


def _get_model_input(model, generated):
    position_encoding = getattr(model, "position_encoding", None)
    max_len = getattr(position_encoding, "max_len", None)
    if max_len is None:
        return generated
    return generated[:, -max_len:]


@torch.no_grad()
def generate_greedy(
    model,
    input_ids,
    max_new_tokens,
):
    """
    Generate sequences using greedy decoding.

    Args:
        model: The language model to use for generation.
        input_ids: The input token IDs to start the generation.
        max_new_tokens: The maximum number of new tokens to generate.

    Returns:
        A tensor containing the generated token IDs.
    """
    # Ensure the model is in evaluation mode
    model.eval()

    # Initialize the generated sequence with the input IDs
    generated = input_ids

    for _ in range(max_new_tokens):
        # Get the model's output logits for the current sequence
        model_input = _get_model_input(model, generated)
        outputs = model(model_input)
        logits = _get_logits(outputs)

        # Get the last token's logits
        next_token_logits = logits[:, -1, :]

        # Greedily select the token with the highest probability
        next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)

        # Append the selected token to the generated sequence
        generated = torch.cat((generated, next_token_id), dim=-1)

    return generated


@torch.no_grad()
def generate_sampling(
    model,
    input_ids,
    max_new_tokens,
):
    """
    Generate sequences using sampling decoding.

    Args:
        model: The language model to use for generation.
        input_ids: The input token IDs to start the generation.
        max_new_tokens: The maximum number of new tokens to generate.

    Returns:
        A tensor containing the generated token IDs.
    """
    # Ensure the model is in evaluation mode
    model.eval()

    # Initialize the generated sequence with the input IDs
    generated = input_ids

    for _ in range(max_new_tokens):
        # Get the model's output logits for the current sequence
        model_input = _get_model_input(model, generated)
        outputs = model(model_input)
        logits = _get_logits(outputs)

        # Get the last token's logits
        next_token_logits = logits[:, -1, :]

        # Sample a token from the probability distribution
        next_token_id = torch.multinomial(torch.softmax(next_token_logits, dim=-1), num_samples=1)

        # Append the sampled token to the generated sequence
        generated = torch.cat((generated, next_token_id), dim=-1)

    return generated
import torch

def create_causal_mask(seq_len):
    """
    Creates a causal mask (look-ahead mask) where positions i cannot attend to positions j > i.
    Returns: [seq_len, seq_len] with 1s where allowed and 0s where blocked.
    """
    # torch.triu returns upper triangular part, so triu(1) is everything above diagonal
    # We want everything below and including diagonal to be 1 (allowed)
    # So we take ones, subtract upper triangle (look-ahead part)
    mask = torch.tril(torch.ones(seq_len, seq_len))
    return mask

def create_padding_mask(seq, pad_idx):
    """
    seq: [batch_size, seq_len]
    Returns: [batch_size, 1, 1, seq_len] with 1s where valid and 0s where pad.
    """
    # (batch, 1, 1, seq_len) to broadcast with (batch, num_heads, seq_len, seq_len)
    mask = (seq != pad_idx).unsqueeze(1).unsqueeze(2)
    return mask.float()

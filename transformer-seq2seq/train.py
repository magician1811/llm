import torch
import torch.nn as nn
import torch.optim as optim
from transformer import Seq2SeqTransformer
from attention_masks import create_causal_mask, create_padding_mask

# --- Configuration ---
# Combined Vocab for simplicity or separate?
# Prompt Inputs: S36-S70. Mix of Paraphrase, Q&A, Text Gen.
# We need a shared vocab or source/target vocabs.
# Let's collect all words from Inputs and Outputs.

DATA = [
    # Input, Output
    ("AI improves healthcare", "AI enhances medical diagnosis and treatment"),
    ("Transformers process data in parallel", "Transformers handle sequences simultaneously"),
    ("What is self-attention?", "Self-attention relates each word to every other word"),
    ("Why is positional encoding required?", "Positional encoding provides word order information"),
    ("In the future, AI will", "In the future, AI will automate decision systems"),
    ("Deep learning models can", "Deep learning models can learn abstract features"),
    ("Machine learning helps", "Machine learning helps in data-driven decisions"),
    ("Attention improves NLP accuracy", "Attention mechanisms increase NLP performance"),
    ("What is autoregression?", "Autoregression generates output tokens sequentially"),
    ("Transformers are useful because", "Transformers are useful because they capture global context")
]

# Build Vocab
special_tokens = ["<PAD>", "<SOS>", "<EOS>"]
all_text = " ".join([d[0] + " " + d[1] for d in DATA])
# Remove punctuation for simple tokenization
import re
all_text = re.sub(r'[^\w\s]', '', all_text).lower()
words = sorted(list(set(all_text.split())))
VOCAB = special_tokens + words
word2idx = {w: i for i, w in enumerate(VOCAB)}
idx2word = {i: w for i, w in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)

D_MODEL = 64
NUM_HEADS = 4
D_FF = 256
NUM_LAYERS = 2
MAX_LEN = 30
BATCH_SIZE = 2 # Small batch

def tokenize(text):
    text = re.sub(r'[^\w\s]', '', text).lower()
    return [word2idx[w] for w in text.split()]

# Prepare Data
src_data = []
tgt_data = []

for inp, out in DATA:
    s = tokenize(inp)
    t = tokenize(out)
    
    # Pad input
    s = s + [word2idx["<PAD>"]] * (MAX_LEN - len(s))
    
    # Target Input (for teacher forcing): <SOS> token1 token2 ...
    # Target Output (for loss): token1 token2 ... <EOS>
    
    t_in = [word2idx["<SOS>"]] + t
    t_out = t + [word2idx["<EOS>"]]
    
    t_in = t_in + [word2idx["<PAD>"]] * (MAX_LEN - len(t_in))
    t_out = t_out + [word2idx["<PAD>"]] * (MAX_LEN - len(t_out))
    
    src_data.append(s)
    tgt_data.append(t_in) # Actually we need separate array for labels if we want t_out
    
src_tensor = torch.LongTensor(src_data)
tgt_in_tensor = torch.LongTensor(tgt_data)
# We need to reconstruct t_out properly for all items
tgt_out_list = []
for inp, out in DATA:
    t = tokenize(out)
    t_out = t + [word2idx["<EOS>"]]
    t_out = t_out + [word2idx["<PAD>"]] * (MAX_LEN - len(t_out))
    tgt_out_list.append(t_out)
tgt_out_tensor = torch.LongTensor(tgt_out_list)

# Model
model = Seq2SeqTransformer(VOCAB_SIZE, VOCAB_SIZE, D_MODEL, NUM_HEADS, D_FF, NUM_LAYERS, MAX_LEN)
criterion = nn.CrossEntropyLoss(ignore_index=word2idx["<PAD>"])
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("Starting Seq2Seq training...")
for epoch in range(150):
    optimizer.zero_grad()
    
    # Create Masks
    # src_mask: [batch, 1, 1, seq_len]
    src_mask = create_padding_mask(src_tensor, word2idx["<PAD>"])
    
    # tgt_mask: [seq_len, seq_len] (causal) & [batch, 1, 1, seq_len] (padding)
    # Combined: we need to mask pad tokens AND future tokens
    # But for simple implementation, decoder usually handles causal mask internally or we pass it.
    # Our decoder.py takes 'tgt_mask'.
    # We need a combined mask: (pad_mask & causal_mask)
    
    tgt_pad_mask = create_padding_mask(tgt_in_tensor, word2idx["<PAD>"]) # [batch, 1, 1, seq_len]
    tgt_len = tgt_in_tensor.size(1)
    tgt_causal_mask = create_causal_mask(tgt_len) # [seq_len, seq_len]
    
    # Combine (broadcast)
    # tgt_mask should handle both. 
    # Usually: mask = torch.max(pad_mask, causal_mask) if 0 is mask. 
    # My attention uses masked_fill(mask==0, -inf). So 1 is keep, 0 is mask.
    # So we need MIN (AND) logic.
    tgt_mask = tgt_pad_mask * tgt_causal_mask.unsqueeze(0).unsqueeze(0)
    
    # Forward
    output, _ = model(src_tensor, tgt_in_tensor, src_mask, tgt_mask)
    
    # Output: [batch, seq_len, vocab_size]
    # Target: [batch, seq_len]
    
    loss = criterion(output.view(-1, VOCAB_SIZE), tgt_out_tensor.view(-1))
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# Save
torch.save(model.state_dict(), "model_seq2seq.pth")
print("Model saved as model_seq2seq.pth")

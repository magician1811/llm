import torch
import torch.nn as nn
import torch.optim as optim
from encoder import TransformerEncoder
import numpy as np

# --- Configuration ---
VOCAB = ["<PAD>", "[MASK]", "[CLS]", "transformers", "use", "attention", "mars", "is", "called", "the", "red", "planet", 
         "online", "learning", "improves", "educational", "access", "exercise", "mental", "health", 
         "cricket", "a", "popular", "sport", "python", "programming", "language", 
         "neural", "networks", "have", "hidden", "layers", "trees", "reduce", "air", "pollution", 
         "robots", "perform", "repetitive", "tasks", "solar", "power", "renewable", "source", "extremely", "powerful"]
# Simple tokenizer: word -> index
word2idx = {w: i for i, w in enumerate(VOCAB)}
idx2word = {i: w for i, w in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)
D_MODEL = 64
NUM_HEADS = 4
D_FF = 256
NUM_LAYERS = 2
MAX_LEN = 20
BATCH_SIZE = 5 # Small batch size for demo

# Samples from the problem description
# Input: "Transformers use [MASK] attention" -> Output: "Transformers use self attention"
# Wait, the problem says "self" in the output but input was [MASK]. 
# I need to add "self" to vocab if it's missing. "self" was missing in my VOCAB list above based on output.
# Let's verify the vocab from all samples.
# Sample 1: Transformers use self attention -> self
# Sample 2: Mars is called the red planet -> red
# Sample 3: Online learning improves educational access -> educational
# Sample 4: Exercise improves mental health -> mental
# Sample 5: Cricket is a popular sport -> popular
# Sample 6: Python is a programming language -> programming
# Sample 7: Neural networks have hidden layers -> hidden
# Sample 8: Trees reduce air pollution -> air
# Sample 9: Robots perform repetitive tasks -> repetitive
# Sample 10: Solar power is a renewable source -> renewable

# Updating VOCAB to include all necessary target words
VOCAB = ["<PAD>", "[MASK]", "[CLS]", "transformers", "use", "attention", "self", "mars", "is", "called", "the", "red", "planet", 
         "online", "learning", "improves", "educational", "access", "exercise", "mental", "health", 
         "cricket", "a", "popular", "sport", "python", "programming", "language", 
         "neural", "networks", "have", "hidden", "layers", "trees", "reduce", "air", "pollution", 
         "robots", "perform", "repetitive", "tasks", "solar", "power", "renewable", "source", "extremely", "powerful"]
word2idx = {w: i for i, w in enumerate(VOCAB)}
idx2word = {i: w for i, w in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)

# Data Preparation
raw_data = [
    ("Transformers use [MASK] attention", "Transformers use self attention", "AI"),
    ("Mars is called the [MASK] planet", "Mars is called the red planet", "Space"),
    ("Online learning improves [MASK] access", "Online learning improves educational access", "Education"),
    ("Exercise improves [MASK] health", "Exercise improves mental health", "Health"),
    ("Cricket is a [MASK] sport", "Cricket is a popular sport", "Sports"),
    ("Python is a [MASK] language", "Python is a programming language", "Computing"),
    ("Neural networks have [MASK] layers", "Neural networks have hidden layers", "AI"),
    ("Trees reduce [MASK] pollution", "Trees reduce air pollution", "Environment"),
    ("Robots perform [MASK] tasks", "Robots perform repetitive tasks", "Robotics"),
    ("Solar power is a [MASK] source", "Solar power is a renewable source", "Energy")
]

def tokenize(sentence):
    return [word2idx.get(w, word2idx["<PAD>"]) for w in sentence.split()]

# We'll treat this as a classification task where classification label is based on Topic?
# The prompt says: "Use the same encoder to classify sentences (e.g., sentiment)."
# The topics are discrete. Let's map them.
TOPICS = list(set([item[2] for item in raw_data]))
topic2idx = {t: i for i, t in enumerate(TOPICS)}

class TransformerMLMClassifier(nn.Module):
    def __init__(self, encoder, vocab_size, num_classes):
        super(TransformerMLMClassifier, self).__init__()
        self.encoder = encoder
        self.mlm_head = nn.Linear(D_MODEL, vocab_size)
        self.cls_head = nn.Linear(D_MODEL, num_classes)
        
    def forward(self, x, mask=None):
        # x: [batch_size, seq_len]
        encoder_output, attns = self.encoder(x, mask)
        
        # MLM Output
        mlm_logits = self.mlm_head(encoder_output) # [batch_size, seq_len, vocab_size]
        
        # Classification Output (Mean pooling or just take first token if [CLS] was used, but we didn't strictly append [CLS] in raw data)
        # Let's assume Mean Pooling for now
        pooled_output = encoder_output.mean(dim=1)
        cls_logits = self.cls_head(pooled_output)
        
        return mlm_logits, cls_logits, attns

# Assemble Batch
inputs = []
targets = []
classes = []

for masked_sent, full_sent, topic in raw_data:
    input_ids = tokenize(masked_sent)
    target_ids = tokenize(full_sent)
    # Pad to MAX_LEN
    input_ids = input_ids + [word2idx["<PAD>"]] * (MAX_LEN - len(input_ids))
    target_ids = target_ids + [word2idx["<PAD>"]] * (MAX_LEN - len(target_ids))
    
    inputs.append(input_ids)
    targets.append(target_ids)
    classes.append(topic2idx[topic])

inputs = torch.LongTensor(inputs)
targets = torch.LongTensor(targets)
classes = torch.LongTensor(classes)

# Model Setup
encoder = TransformerEncoder(VOCAB_SIZE, D_MODEL, NUM_HEADS, D_FF, NUM_LAYERS, MAX_LEN)
model = TransformerMLMClassifier(encoder, VOCAB_SIZE, len(TOPICS))
criterion_mlm = nn.CrossEntropyLoss(ignore_index=word2idx["<PAD>"])
criterion_cls = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training Loop
print(f"Starting training for {200} epochs...")
for epoch in range(200):
    optimizer.zero_grad()
    
    # Forward
    mlm_logits, cls_logits, _ = model(inputs)
    
    # MLM Loss: Only predict masked tokens? Or reconstruction? 
    # Usually MLM only calculates loss on masked tokens, but here we can try to reconstruct the whole sentence or just the mask.
    # Given the prompt says "Reconstructing masked text", full reconstruction is often easier to implement simply.
    # However, strict MLM only penalizes masked positions. Let's do full sequence reconstruction for simplicity (Autoencoding).
    loss_mlm = criterion_mlm(mlm_logits.view(-1, VOCAB_SIZE), targets.view(-1))
    
    # Classification Loss
    loss_cls = criterion_cls(cls_logits, classes)
    
    loss = loss_mlm + loss_cls
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f} (MLM: {loss_mlm.item():.4f}, CLS: {loss_cls.item():.4f})")

# Testing / Inference
print("\n--- Inference Results ---")
model.eval()
with torch.no_grad():
    mlm_logits, cls_logits, attns = model(inputs)
    predictions = torch.argmax(mlm_logits, dim=-1)
    
    for i, (inp, pred) in enumerate(zip(inputs, predictions)):
        folder_masked_sent = " ".join([idx2word[idx.item()] for idx in inp if idx.item() != word2idx["<PAD>"]])
        reconstructed_sent = " ".join([idx2word[idx.item()] for idx in pred if idx.item() != word2idx["<PAD>"]])
        print(f"Input: {folder_masked_sent}")
        print(f"Output: {reconstructed_sent}")
        print("-" * 30)
    
    # Save model for visualization
    torch.save(model.state_dict(), "model_exp1.pth")
    print("Model saved as model_exp1.pth")

import torch
import matplotlib.pyplot as plt
from encoder import TransformerEncoder
from train_mlm import TransformerMLMClassifier, VOCAB_SIZE, D_MODEL, NUM_HEADS, D_FF, NUM_LAYERS, MAX_LEN, word2idx, idx2word, tokenize, TOPICS
import numpy as np

def plot_attention(attention, sentence, head=0):
    """
    attention: [seq_len, seq_len]
    sentence: list of words
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(1, 1, 1)
    
    # Slice attention to the length of the sentence
    seq_len = len(sentence)
    attention = attention[:seq_len, :seq_len]
    
    cax = ax.matshow(attention, cmap='viridis')
    fig.colorbar(cax)
    
    ax.set_xticks(np.arange(len(sentence)))
    ax.set_yticks(np.arange(len(sentence)))
    ax.set_xticklabels(sentence, rotation=90)
    ax.set_yticklabels(sentence)
    
    plt.xlabel('Keys')
    plt.ylabel('Queries')
    plt.title(f'Head {head+1} Self-Attention')
    plt.show()

def main():
    # Load Model
    encoder = TransformerEncoder(VOCAB_SIZE, D_MODEL, NUM_HEADS, D_FF, NUM_LAYERS, MAX_LEN)
    model = TransformerMLMClassifier(encoder, VOCAB_SIZE, len(TOPICS))
    
    try:
        model.load_state_dict(torch.load("model_exp1.pth"))
        print("Model loaded.")
    except FileNotFoundError:
        print("Model file not found. Please run train_mlm.py first.")
        return

    model.eval()
    
    # Test Sentence
    test_sentence = "Transformers use [MASK] attention"
    print(f"Test Sentence: {test_sentence}")
    input_ids = tokenize(test_sentence)
    # Pad just for the model forward pass, but we'll slice for viz
    padded_input_ids = input_ids + [word2idx["<PAD>"]] * (MAX_LEN - len(input_ids))
    input_tensor = torch.LongTensor([padded_input_ids])
    
    with torch.no_grad():
        _, _, attns = model(input_tensor)
        
    # Get attention maps from the last layer [batch, num_heads, seq_len, seq_len]
    # We'll visualize the first head of the last layer
    last_layer_attn = attns[-1]
    attn_head0 = last_layer_attn[0, 0, :, :].detach().numpy()
    
    # Token labels
    tokens = [idx2word[i] for i in input_ids]
    
    print("Plotting attention map...")
    plot_attention(attn_head0, tokens)

if __name__ == "__main__":
    main()

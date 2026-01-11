import torch
from transformer import Seq2SeqTransformer
from train import VOCAB_SIZE, D_MODEL, NUM_HEADS, D_FF, NUM_LAYERS, MAX_LEN, word2idx, idx2word, tokenize
from attention_masks import create_causal_mask, create_padding_mask
import numpy as np

def greedy_decode(model, src, src_mask, max_len, start_symbol):
    # src: [1, seq_len]
    memory = model.encode(src, src_mask)
    # Start with [[start_symbol]]
    ys = torch.ones(1, 1).fill_(start_symbol).type(torch.long)
    
    for i in range(max_len-1):
        tgt_mask = create_causal_mask(ys.size(1))
        out, _ = model.decode(ys, memory, src_mask, tgt_mask)
        # out: [1, seq_len, d_model]
        prob = model.fc_out(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        next_word = next_word.item()
        
        ys = torch.cat([ys, torch.ones(1, 1).type_as(src.data).fill_(next_word)], dim=1)
        if next_word == word2idx["<EOS>"]:
            break
            
    return ys

def translate(model, src_sentence):
    model.eval()
    src = torch.tensor([tokenize(src_sentence)]).long()
    src_mask = create_padding_mask(src, word2idx["<PAD>"])
    out_tokens = greedy_decode(model, src, src_mask, MAX_LEN, word2idx["<SOS>"])
    
    out_text = []
    for i in range(1, out_tokens.size(1)): # Skip SOS
        sym = out_tokens[0, i].item()
        if sym == word2idx["<EOS>"]:
            break
        out_text.append(idx2word[sym])
        
    return " ".join(out_text)

def main():
    model = Seq2SeqTransformer(VOCAB_SIZE, VOCAB_SIZE, D_MODEL, NUM_HEADS, D_FF, NUM_LAYERS, MAX_LEN)
    try:
        model.load_state_dict(torch.load("model_seq2seq.pth"))
        print("Model loaded.")
    except FileNotFoundError:
        print("Model file not found. Run train.py first.")
        return

    # Test cases from the prompt (mixed types)
    test_cases = [
        "What is self-attention?",
        "AI improves healthcare",
        "Transformers process data in parallel",
        "Deep learning models can"
    ]
    
    print("\n--- Inference Results ---")
    for sentiment in test_cases:
        print(f"Input: {sentiment}")
        translated = translate(model, sentiment)
        print(f"Output: {translated}")
        print("-" * 30)

if __name__ == "__main__":
    main()

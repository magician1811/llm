# Experiment 1: Transformer Encoder (Autoencoding)

## Objective
To understand Transformer Encoder, Self-Attention, and Autoencoding by:
- Reconstructing masked text (Masked Language Modeling)
- Perform sentence classification

## Architecture
The model consists of a **Transformer Encoder** which is a stack of layers. Each layer has:
1. **Multi-Head Self-Attention**: Allows the model to attend to different parts of the input sequence simultaneously.
2. **Feed-Forward Network**: Processes the information independently at each position.
3. **Add & Norm**: Residual connections and Layer Normalization for stable training.

### Encoder Architecture Diagram
```mermaid
graph TD
    Input[Input Embeddings + Positional Encoding] --> Layer1
    subgraph EncoderLayer [Encoder Layer]
        MHA[Multi-Head Attention]
        AddNorm1[Add & Norm]
        FFN[Feed Forward]
        AddNorm2[Add & Norm]
        
        MHA --> AddNorm1
        AddNorm1 --> FFN
        FFN --> AddNorm2
    end
    Layer1[Encoder Layer 1] --> Layer2[Encoder Layer 2] --> Output[Output Encodings]
```

## Explanation of Autoencoding
In this experiment, we use a **Masked Language Model (MLM)** approach, similar to BERT. 
1. **Input**: A sentence with some tokens replaced by `[MASK]`.
2. **Encoding**: The Transformer Encoder processes the sequence, using self-attention to understand the context of each word (including the masked one) based on its neighbors.
3. **Reconstruction**: The model predicts the original identity of the masked token based on the encoded representation.
This is "Autoencoding" because the model learns to compress and reconstruct the input data, but with a denoising objective (masked tokens).

## Results
### Sample Input/Output
After training on the provided student samples, the model can reconstruct the masked words:

**Input**: "Transformers use [MASK] attention"
**Output**: "Transformers use self attention"

**Input**: "Mars is called the [MASK] planet"
**Output**: "Mars is called the red planet"

### Attention Heatmaps
The attention mechanism allows us to visualize what the model focuses on.
*(Note: Run `visualize_attention.py` to see the live plot)*
The heatmap shows how much attention the word at position `j` pays to the word at position `i`.

## Files
- `encoder.py`: Implementation of Transformer Encoder.
- `attention.py`: Implementation of Multi-Head Attention.
- `positional_encoding.py`: Sinusoidal Positional Encoding.
- `train_mlm.py`: Training script for MLM and Classification.
- `visualize_attention.py`: Script to generate attention heatmaps.

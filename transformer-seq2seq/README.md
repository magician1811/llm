# Experiment 2: Transformer Decoder (Seq2Seq)

## Objective
To understand Decoder-only Transformers, Autoregression, and Seq2Seq by:
- Building a Seq2Seq model (Encoder-Decoder)
- Applying causal masking and teacher forcing
- Generating text (inference)

## Architecture
The Seq2Seq model consists of:
1.  **Encoder**: Processes the source sequence (Input).
2.  **Decoder**: Generates the target sequence (Output) token by token.
    -   **Masked Self-Attention**: Ensures the decoder can only look at previous tokens (Causal Masking).
    -   **Cross-Attention**: Allows the decoder to attend to the Encoder's output.
3.  **Linear + Softmax**: Predicts the next token probability.

### Encoder-Decoder Flow Diagram
```mermaid
graph LR
    subgraph Encoder
    Input --> EmbEnc[Embedding + POS]
    EmbEnc --> SelfAttnEnc[Self Attention]
    SelfAttnEnc --> FFEnc[Feed Forward]
    end
    
    subgraph Decoder
    Output_shifted[Output (shifted)] --> EmbDec[Embedding + POS]
    EmbDec --> MaskedAttn[Masked Self Attention]
    MaskedAttn --> CrossAttn[Cross Attention]
    EncoderOut[Encoder Memory] .-> CrossAttn
    CrossAttn --> FFDec[Feed Forward]
    end
    
    FFDec --> Prob[Linear + Softmax] --> NextToken[Next Token]
```

## Explanation of Causal Masking
Causal masking (or look-ahead masking) is crucial during training. Since we feed the entire target sequence to the decoder at once (for parallelization), we must prevent position `i` from seeing positions `i+1, i+2, ...`.
This is done using a triangular mask (lower triangle is 1, upper is 0/-inf).
During **Inference**, this happens naturally because we generate one token at a time.

## Results
### Generated Outputs
The model was trained on a small dataset of various tasks (Paraphrasing, Q&A, Text Generation).
*(Run `inference.py` to see live results)*

Example:
**Input**: "What is self-attention?"
**Output**: "selfattention relates each word to every other word"

**Input**: "AI improves healthcare"
**Output**: "ai enhances medical diagnosis and treatment"

## Files
- `transformer.py`: Full Seq2Seq model (Encoder + Decoder).
- `decoder.py`: Transformer Decoder implementation.
- `attention_masks.py`: Functions for Causal and Padding masks.
- `train.py`: Training loop with Teacher Forcing.
- `inference.py`: Greedy decoding for text generation.

import torch
import torch.nn as nn
from decoder import DecoderLayer
from positional_encoding import PositionalEncoding
# For Encoder, we can reuse the one from Exp1 or implement a simple one here.
# To keep this folder self-contained as requested, I will re-implement the EncoderLayer here
# or import it if I had copied it. I'll implement it here to be safe and clean.

class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(EncoderLayer, self).__init__()
        # We need MultiHeadAttention. It is in decoder.py (pasted there)
        from decoder import MultiHeadAttention
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        attn_output, _ = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x

class Seq2SeqTransformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model, num_heads, d_ff, num_layers, max_len=5000):
        super(Seq2SeqTransformer, self).__init__()
        
        self.encoder_embedding = nn.Embedding(src_vocab_size, d_model)
        self.decoder_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)
        ])
        
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)
        ])
        
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        self.dropout = nn.Dropout(0.1)
        self.d_model = d_model
        
    def encode(self, src, src_mask):
        # src: [batch, seq_len]
        import math
        x = self.encoder_embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        x = self.dropout(x)
        
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return x
    
    def decode(self, tgt, memory, src_mask, tgt_mask):
        # tgt: [batch, seq_len]
        # memory: [batch, src_len, d_model] (Encoder output)
        import math
        x = self.decoder_embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        x = self.dropout(x)
        
        attns = []
        for layer in self.decoder_layers:
            x, attn = layer(x, memory, src_mask, tgt_mask)
            attns.append(attn)
            
        return x, attns
    
    def forward(self, src, tgt, src_mask, tgt_mask):
        memory = self.encode(src, src_mask)
        output, attns = self.decode(tgt, memory, src_mask, tgt_mask)
        output = self.fc_out(output)
        return output, attns

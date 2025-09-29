
import math
import torch
from torch import nn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        T = x.size(1)
        return x + self.pe[:, :T, :]

class TemporalTransformerClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, d_model=256, n_layers=3, n_heads=4, dim_ff=1024, dropout=0.1):
        super().__init__()
        self.in_proj = nn.Linear(input_dim, d_model)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=dim_ff, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.pos = PositionalEncoding(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def forward(self, x):
        x = self.in_proj(x)
        x = self.pos(x)
        x = self.encoder(x)
        x = self.norm(x)
        return self.head(x[:, -1, :])

class TemporalTransformerCTC(nn.Module):
    def __init__(self, input_dim, vocab_size, d_model=256, n_layers=3, n_heads=4, dim_ff=1024, dropout=0.1):
        super().__init__()
        self.in_proj = nn.Linear(input_dim, d_model)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=dim_ff, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.pos = PositionalEncoding(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.in_proj(x)
        x = self.pos(x)
        x = self.encoder(x)
        x = self.norm(x)
        return self.out(x)  # [B,T,V]

# models/state_only_transformer.py
import math, torch
import torch.nn as nn

class SinusoidalPE(nn.Module):
    ...

class StateOnlyTransformer(nn.Module):
    def __init__(self, state_dim, target_dim, seq_len, pred_h,
                 d_model=128, nhead=4, enc_layers=2, dec_layers=2, mlp_ratio=4):
        super().__init__()
        self.seq_len, self.pred_h = seq_len, pred_h
        self.state_proj = nn.Linear(state_dim, d_model)
        self.pe = SinusoidalPE(d_model, max_len=max(seq_len, pred_h)+32)
        enc = nn.TransformerEncoderLayer(d_model, nhead, d_model*mlp_ratio, batch_first=True, activation="gelu")
        dec = nn.TransformerDecoderLayer(d_model, nhead, d_model*mlp_ratio, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, num_layers=enc_layers)
        self.decoder = nn.TransformerDecoder(dec, num_layers=dec_layers)
        self.action_query = nn.Parameter(torch.randn(pred_h, d_model)*0.02)
        self.head = nn.Linear(d_model, target_dim)
    def forward(self, states):  # [B,L,Ds]
        B = states.size(0)
        mem = self.encoder(self.pe(self.state_proj(states)))
        tgt = self.pe(self.action_query.unsqueeze(0).expand(B, -1, -1))
        out = self.decoder(tgt=tgt, memory=mem)
        return self.head(out)  # [B,H,Dt]

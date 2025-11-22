import torch
import torch.nn as nn

# ==== FACTR风格 Positional Encoding ====
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=128):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [B, T, d_model]
        return x + self.pe[:x.size(1)].unsqueeze(0)

from models.vit_backbone import ViTBackboneFrozen

class TransformerPolicy(nn.Module):
    def __init__(
        self, 
        window=10, 
        state_dim=9,       
        delta_dim=8,       
        d_model=768, 
        nhead=8, 
        nlayers=4,
        pred_horizon=5
    ):
        super().__init__()
        self.img_encoder = ViTBackboneFrozen(out_dim=d_model)
        self.state_proj = nn.Linear(state_dim, d_model)
        self.obs_proj = nn.Linear(2*d_model, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)
        decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=nlayers)
        self.action_query = nn.Embedding(pred_horizon, d_model)
        self.head = nn.Linear(d_model, delta_dim)
        self.pred_horizon = pred_horizon
        self.delta_dim = delta_dim

    def forward(self, imgs, states):
        # imgs: [B, T, 3, 224, 224], states: [B, T, state_dim]
        B, T = imgs.shape[0], imgs.shape[1]
        img_feat = self.img_encoder(imgs)             # [B, T, d_model]
        state_feat = self.state_proj(states)          # [B, T, d_model]
        obs_tokens = torch.cat([img_feat, state_feat], dim=-1)   # [B, T, 2*d_model]
        obs_tokens = self.obs_proj(obs_tokens)        # [B, T, d_model]
        obs_tokens = self.pos_enc(obs_tokens)         # 加上位置编码

        memory = self.encoder(obs_tokens)             # [B, T, d_model]

        # action_query: [pred_horizon, d_model] -> [B, pred_horizon, d_model]
        action_query = self.action_query.weight.unsqueeze(0).expand(B, -1, -1)
        action_query = self.pos_enc(action_query)

        output = self.decoder(tgt=action_query, memory=memory)   # [B, pred_horizon, d_model]
        out = self.head(output)                                  # [B, pred_horizon, delta_dim]
        return out

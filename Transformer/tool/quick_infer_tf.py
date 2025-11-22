# quick_infer_tf.py
import argparse, math, torch, torch.nn as nn
import pandas as pd, numpy as np

class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
    def forward(self, x): return x + self.pe[:x.size(1)].unsqueeze(0)

class StateOnlyTransformer(nn.Module):
    def __init__(self, state_dim, target_dim, seq_len, pred_h, arch):
        super().__init__()
        d_model = arch["d_model"]; nhead = arch["nhead"]
        enc_layers = arch["enc_layers"]; dec_layers = arch["dec_layers"]
        mlp_ratio = arch["mlp_ratio"]
        self.seq_len, self.pred_h = seq_len, pred_h
        self.state_proj = nn.Linear(state_dim, d_model)
        self.pe = SinusoidalPE(d_model, max_len=max(seq_len, pred_h)+64)
        enc = nn.TransformerEncoderLayer(d_model, nhead, d_model*mlp_ratio, batch_first=True, activation="gelu")
        dec = nn.TransformerDecoderLayer(d_model, nhead, d_model*mlp_ratio, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, num_layers=enc_layers)
        self.decoder = nn.TransformerDecoder(dec, num_layers=dec_layers)
        self.action_query = nn.Parameter(torch.randn(pred_h, d_model)*0.02)
        self.head = nn.Linear(d_model, target_dim)
    def forward(self, s):
        B = s.size(0)
        mem = self.encoder(self.pe(self.state_proj(s)))
        tgt = self.pe(self.action_query.unsqueeze(0).expand(B, -1, -1))
        out = self.decoder(tgt=tgt, memory=mem)
        return self.head(out)

def load_csv_states(path, state_names):
    df = pd.read_csv(path).replace([np.inf,-np.inf], np.nan).dropna()
    # 映射你的原始列名到标准名
    REN = {"cmd":"grip_cmd","hand_z":"z","tcp_normal":"Fn","tcp_tangent":"Ft","tcp_force":"Ftot"}
    for k,v in REN.items():
        if k in df.columns: df.rename(columns={k:v}, inplace=True)
    return df[state_names].to_numpy(np.float32)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/state_only_gripz_tf.pt")
    ap.add_argument("--csv", required=True)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    L, H = ck["seq_len"], ck["pred_h"]
    Ds, Dt = ck["state_dim"], ck["target_dim"]
    arch = ck["arch"]
    state_names = ck["stats"]["state_names"] or ["grip_cmd","z","Fn","Ft","Ftot"]

    # 模型
    model = StateOnlyTransformer(Ds, Dt, L, H, arch)
    model.load_state_dict(ck["model"]); model.eval()

    # 归一化
    Smean = ck["stats"]["state_mean"].float(); Sstd = ck["stats"]["state_std"].float()
    Tmean = ck["stats"]["target_mean"].float(); Tstd = ck["stats"]["target_std"].float()
    def norm_s(x): return (x - Smean) / Sstd
    def denorm_t(y): return y * Tstd + Tmean

    S = load_csv_states(args.csv, state_names)
    if len(S) < L: raise SystemExit(f"CSV 行数 {len(S)} 不足 L={L}")
    window = torch.from_numpy(S[-L:]).unsqueeze(0)  # [1,L,Ds]
    with torch.no_grad():
        pred = model(norm_s(window))  # [1,H,Dt]
    out = denorm_t(pred[0]).numpy()
    print("未来 H 步 [grip_cmd, z] 预测：")
    np.set_printoptions(precision=4, suppress=True)
    print(out)

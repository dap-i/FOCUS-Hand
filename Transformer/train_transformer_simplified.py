# train_transformer_simplified_v2.py
import os, math, random, torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

# ---------- 路径/超参 ----------
DS_PT    = "dataset/train.pt"
STATS_PT = "dataset/norm_stats.pt"
CKPT_BEST= "checkpoints/state_only_gripz_tf2.pt"
CKPT_LAST= "checkpoints/state_only_gripz_tf_last.pt"

DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS   = 50
BATCH    = 128
LR       = 3e-4
VAL_RATIO= 0.1
SEED     = 42

D_MODEL  = 256
NHEAD    = 8
ENC_LAYERS = 3
DEC_LAYERS = 3
MLP_RATIO  = 4

# ---------- 位置编码 ----------
class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
    def forward(self, x):
        return x + self.pe[:x.size(1)].unsqueeze(0)

# ---------- 模型 ----------
class StateOnlyTransformer(nn.Module):
    def __init__(self, state_dim, target_dim, seq_len, pred_h,
                 d_model=D_MODEL, nhead=NHEAD, enc_layers=ENC_LAYERS, dec_layers=DEC_LAYERS, mlp_ratio=MLP_RATIO):
        super().__init__()
        self.seq_len, self.pred_h = seq_len, pred_h
        self.state_proj = nn.Linear(state_dim, d_model)
        self.pe = SinusoidalPE(d_model, max_len=max(seq_len, pred_h)+64)

        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                               dim_feedforward=d_model*mlp_ratio,
                                               batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers)

        dec_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead,
                                               dim_feedforward=d_model*mlp_ratio,
                                               batch_first=True, activation="gelu")
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)

        self.action_query = nn.Parameter(torch.randn(pred_h, d_model) * 0.02)
        self.head = nn.Linear(d_model, target_dim)

    def forward(self, states):  # [B,L,Ds]
        B = states.size(0)
        mem = self.encoder(self.pe(self.state_proj(states)))          # [B,L,D]
        tgt = self.pe(self.action_query.unsqueeze(0).expand(B, -1, -1)) # [B,H,D]
        out = self.decoder(tgt=tgt, memory=mem)                       # [B,H,D]
        return self.head(out)                                         # [B,H,Dt]

# ---------- 工具 ----------
def set_seed(s=SEED):
    random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def cosine_with_warmup(optimizer, num_warmup, num_steps, min_lr_ratio=1e-1):
    def fn(step):
        if step < num_warmup: return float(step)/max(1,num_warmup)
        prog = float(step-num_warmup)/max(1,num_steps-num_warmup)
        return max(min_lr_ratio, 0.5*(1+math.cos(math.pi*prog)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)

# ---------- 训练入口 ----------
def main():
    os.makedirs("checkpoints", exist_ok=True)
    set_seed()

    # 读取数据
    ds = torch.load(DS_PT)
    stats = torch.load(STATS_PT)
    S = ds["states"].float()
    T = ds["targets"].float()
    L, H = S.shape[1], T.shape[1]
    Ds, Dt = S.shape[2], T.shape[2]
    print(f"[INFO] S:{S.shape} T:{T.shape}  L={L} H={H}  Ds={Ds} Dt={Dt}")

    Smean, Sstd = stats["state_mean"].float(), stats["state_std"].float()
    Tmean, Tstd = stats["target_mean"].float(), stats["target_std"].float()
    def norm_s(x):
        return (x - Smean.to(x.device)) / Sstd.to(x.device)

    def norm_t(y):
        return (y - Tmean.to(y.device)) / Tstd.to(y.device)


    class TensorSet(torch.utils.data.Dataset):
        def __init__(self, S, T): self.S, self.T = S, T
        def __len__(self): return self.S.shape[0]
        def __getitem__(self, i): return self.S[i], self.T[i]

    full = TensorSet(S, T)
    n_val = max(1, int(len(full)*VAL_RATIO))
    n_tr  = max(1, len(full) - n_val)
    tr_set, va_set = random_split(full, [n_tr, n_val], generator=torch.Generator().manual_seed(SEED))
    tr_loader = DataLoader(tr_set, batch_size=min(BATCH, n_tr), shuffle=True, num_workers=0, drop_last=False)
    va_loader = DataLoader(va_set, batch_size=min(BATCH, n_val), shuffle=False, num_workers=0, drop_last=False)
    print(f"[INFO] train iters: {len(tr_loader)}  val iters: {len(va_loader)}")

    # 建模
    model = StateOnlyTransformer(Ds, Dt, L, H).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9,0.999), weight_decay=1e-4)
    steps = max(1, EPOCHS*max(1,len(tr_loader)))
    sched = cosine_with_warmup(opt, num_warmup=max(100, len(tr_loader)), num_steps=steps)
    crit  = nn.MSELoss()

    best = float("inf")
    for epoch in range(1, EPOCHS+1):
        # train
        model.train(); tr_loss=0.0; n=0
        for s,t in tr_loader:
            s,t = s.to(DEVICE), t.to(DEVICE)
            s,t = norm_s(s), norm_t(t)
            pred = model(s)
            loss = crit(pred, t)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            bs = s.size(0); tr_loss += loss.item()*bs; n += bs
        tr_loss = tr_loss/max(1,n)

        # val
        model.eval(); va_loss=0.0; m=0
        with torch.no_grad():
            for s,t in va_loader:
                s,t = s.to(DEVICE), t.to(DEVICE)
                s,t = norm_s(s), norm_t(t)
                pred = model(s)
                loss = crit(pred, t)
                bs = s.size(0); va_loss += loss.item()*bs; m += bs
        va_loss = va_loss/max(1,m) if m>0 else float("nan")
        print(f"[{epoch:03d}/{EPOCHS}] train {tr_loss:.6f}  val {va_loss:.6f}  lr {sched.get_last_lr()[0]:.2e}")

        # 每轮都保存一个 last，便于你查看
        torch.save({
            "model": model.state_dict(),
            "seq_len": L, "pred_h": H, "state_dim": Ds, "target_dim": Dt,
            "arch": {"d_model":D_MODEL,"nhead":NHEAD,"enc_layers":ENC_LAYERS,"dec_layers":DEC_LAYERS,"mlp_ratio":MLP_RATIO},
            "stats": {"state_mean":Smean, "state_std":Sstd, "target_mean":Tmean, "target_std":Tstd,
                      "state_names": ds.get("state_names"), "target_names": ds.get("target_names")}
        }, CKPT_LAST)

        # 只要验证集更好就更新 best
        if va_loss < best:
            best = va_loss
            torch.save({
                "model": model.state_dict(),
                "seq_len": L, "pred_h": H, "state_dim": Ds, "target_dim": Dt,
                "arch": {"d_model":D_MODEL,"nhead":NHEAD,"enc_layers":ENC_LAYERS,"dec_layers":DEC_LAYERS,"mlp_ratio":MLP_RATIO},
                "stats": {"state_mean":Smean, "state_std":Sstd, "target_mean":Tmean, "target_std":Tstd,
                          "state_names": ds.get("state_names"), "target_names": ds.get("target_names")}
            }, CKPT_BEST)
            print(f"  ↳ saved {CKPT_BEST} (best val {best:.6f})")

if __name__ == "__main__":
    main()

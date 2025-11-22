# tool/compute_norm_from_pt.py
import argparse, torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pt", required=True)
    ap.add_argument("--out-stats", required=True)
    args = ap.parse_args()

    ds = torch.load(args.train_pt)

    # 改用 reshape，兼容非连续张量
    S = ds["states"].float().reshape(-1, ds["states"].shape[-1])   # [N*L, state_dim]
    T = ds["targets"].float().reshape(-1, ds["targets"].shape[-1]) # [N*H, target_dim]

    stats = {
        "state_mean": S.mean(0),
        "state_std":  S.std(0).clamp_min(1e-6),
        "target_mean": T.mean(0),
        "target_std":  T.std(0).clamp_min(1e-6),
        "state_names": ds.get("state_names", None),
        "target_names": ds.get("target_names", None),
    }
    torch.save(stats, args.out_stats)
    print("saved:", args.out_stats)
    print("state_mean:", stats["state_mean"].shape, "target_mean:", stats["target_mean"].shape)
    print("state_names:", stats["state_names"], "target_names:", stats["target_names"])

if __name__ == "__main__":
    main()

# tool/csv_to_pt.py
# -*- coding: utf-8 -*-
import argparse, os, glob
from typing import List, Tuple
import numpy as np
import pandas as pd
import torch

def _dropna_and_numpy(df: pd.DataFrame, cols: List[str], dtype=np.float32) -> np.ndarray:
    sub = df[cols].copy()
    sub = sub.replace([np.inf, -np.inf], np.nan).dropna()
    return sub.to_numpy(dtype=dtype)

def _resample_df(df: pd.DataFrame, time_col: str, target_hz: float) -> pd.DataFrame:
    """按 target_hz 重采样（time_col 可为数值秒或可解析时间戳）。"""
    if time_col not in df.columns or target_hz <= 0:
        return df
    ts = df[time_col]
    try:
        # 可解析时间戳
        tindex = pd.to_datetime(ts, errors="raise")
        df = df.set_index(tindex)
    except Exception:
        # 数值秒
        t0 = float(ts.iloc[0])
        dt = (ts - t0).astype(float)
        df = df.set_index(pd.to_timedelta(dt, unit="s"))
    rule = f"{1000.0/float(target_hz):.6f}ms"
    # 只对数值列做均值，避免字符串列报错
    df = df.resample(rule).mean(numeric_only=True).interpolate("time").reset_index(drop=True)
    return df

def make_samples(df: pd.DataFrame, seq_len: int, pred_h: int,
                 cols_state: Tuple[str, ...], cols_target: Tuple[str, ...]):
    S = _dropna_and_numpy(df, list(cols_state))
    T = _dropna_and_numpy(df, list(cols_target))
    N = min(len(S), len(T))
    S, T = S[:N], T[:N]
    total = N - (seq_len + pred_h) + 1
    if total <= 0:
        return (np.empty((0, seq_len, len(cols_state)), np.float32),
                np.empty((0, pred_h, len(cols_target)), np.float32))
    xs, ys = [], []
    for t0 in range(total):
        xs.append(S[t0:t0+seq_len])
        ys.append(T[t0+seq_len:t0+seq_len+pred_h])
    return np.stack(xs), np.stack(ys)

def main():
    ap = argparse.ArgumentParser(
        description="CSV -> .pt (states=5: cmd,z,Fn,Ft,Ftot; targets=2: cmd,z)"
    )
    ap.add_argument("--csv-glob", required=True, help='例如 ".\\tool\\train\\*.csv"')
    ap.add_argument("--out-pt", required=True, help="输出 .pt 路径，例如 .\\dataset\\train.pt")

    # 频率/窗口
    ap.add_argument("--time-col", default="time")
    ap.add_argument("--resample-hz", type=float, default=15.0)
    ap.add_argument("--seq-len", type=int, default=30)
    ap.add_argument("--pred-h", type=int, default=5)

    # 列名（按你的 CSV；无需再传 z_cmd）
    ap.add_argument("--col-grip",  default="cmd")
    ap.add_argument("--col-z",     default="hand_z")
    ap.add_argument("--col-fn",    default="tcp_normal")
    ap.add_argument("--col-ft",    default="tcp_tangent")
    ap.add_argument("--col-ftx",   default="")
    ap.add_argument("--col-fty",   default="")
    ap.add_argument("--col-ftotal",default="tcp_force")

    # 目标（就是 cmd, hand_z）
    ap.add_argument("--target-cols", default="cmd,hand_z")
    args = ap.parse_args()

    # 收集文件
    files = sorted(glob.glob(args.csv_glob)) or ([args.csv_glob] if os.path.isfile(args.csv_glob) else [])
    if not files:
        raise FileNotFoundError(f"找不到 CSV：{args.csv_glob}")

    # 解析目标列
    raw_target_cols = [c.strip() for c in args.target_cols.split(",") if c.strip()]
    if not raw_target_cols:
        raise ValueError("target-cols 不能为空")

    Xs, Ys = [], []
    kept, skipped = 0, 0
    need = args.seq_len + args.pred_h

    for fp in files:
        # 用 utf-8-sig，自动去掉 BOM；engine=python 可容忍奇异分隔
        df = pd.read_csv(fp, encoding="utf-8-sig", engine="python")

        # 清理非数值说明列（若存在就忽略掉）
        df.drop(columns=["z_source", "step"], errors="ignore", inplace=True)

        # 把会用到的列强转为数值（非数值->NaN）
        for c in [args.col_grip, args.col_z, args.col_fn, args.col_ft, args.col_ftotal]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        # —— 映射到内部统一列名 ——
        rename_map = {args.col_grip:"grip_cmd", args.col_z:"z", args.col_fn:"Fn"}
        # 切向力：若有 tx/ty 就合成，否则用 col-ft
        if args.col_ftx and args.col_fty and (args.col_ftx in df.columns) and (args.col_fty in df.columns):
            df["Ft"] = np.sqrt(
                df[args.col_ftx].to_numpy(np.float32)**2 +
                df[args.col_fty].to_numpy(np.float32)**2
            ).astype(np.float32)
        else:
            rename_map[args.col_ft] = "Ft"
        if args.col_ftotal in df.columns:
            rename_map[args.col_ftotal] = "Ftot"

        for k, v in list(rename_map.items()):
            if k in df.columns and v not in df.columns:
                df.rename(columns={k: v}, inplace=True)

        # 合力兜底
        if "Ftot" not in df.columns:
            if ("Fn" not in df.columns) or ("Ft" not in df.columns):
                print(f"[SKIP] {os.path.basename(fp)} 缺少 Ftot 且缺少 Fn/Ft")
                skipped += 1
                continue
            df["Ftot"] = np.sqrt(
                df["Fn"].to_numpy(np.float32)**2 + df["Ft"].to_numpy(np.float32)**2
            ).astype(np.float32)

        # 时间排序/重采样
        if args.time_col in df.columns and args.resample_hz and args.resample_hz > 0:
            df = df.sort_values(args.time_col).reset_index(drop=True)
            df = _resample_df(df, args.time_col, args.resample_hz)

        # 状态5维（不含 z_cmd）
        state_cols = ["grip_cmd", "z", "Fn", "Ft", "Ftot"]

        # 目标列映射（支持原名/内部名）
        mapped_targets = []
        for c in raw_target_cols:
            if c in df.columns:
                mapped_targets.append(c)
            elif c in ("grasp_cmd","cmd", args.col_grip):
                mapped_targets.append("grip_cmd")
            elif c in ("hand_z", args.col_z):
                mapped_targets.append("z")
            else:
                raise KeyError(f"{os.path.basename(fp)}: 未找到目标列 {c}")

        # 前后填充，避免边缘 NaN
        for c in state_cols + mapped_targets:
            if c in df.columns:
                df[c] = df[c].ffill().bfill()

        rows_before = len(df)
        X, Y = make_samples(df, args.seq_len, args.pred_h,
                            cols_state=tuple(state_cols),
                            cols_target=tuple(mapped_targets))

        if len(X) == 0:
            print(f"[WARN] {os.path.basename(fp)} 有效样本=0 (rows={rows_before}, need>={need})")
            skipped += 1
            continue

        Xs.append(X); Ys.append(Y); kept += 1
        print(f"[OK] {os.path.basename(fp)}: X{tuple(X.shape)} Y{tuple(Y.shape)} kept={kept} skipped={skipped}")

    if not Xs:
        raise RuntimeError("没有任何有效样本")

    X = np.concatenate(Xs, axis=0)
    Y = np.concatenate(Ys, axis=0)

    out_dir = os.path.dirname(args.out_pt)
    if out_dir: os.makedirs(out_dir, exist_ok=True)

    torch.save({
        "states": torch.from_numpy(X),           # [N, L, 5]
        "targets": torch.from_numpy(Y),          # [N, H, 2] -> [grip_cmd, z]
        "state_names": state_cols,
        "target_names": mapped_targets,
        "seq_len": args.seq_len,
        "pred_h": args.pred_h,
    }, args.out_pt)

    print("\nSaved:", args.out_pt)
    print("states:", X.shape, "targets:", Y.shape)
    print("state_names:", state_cols)
    print("target_names:", mapped_targets)

if __name__ == "__main__":
    main()

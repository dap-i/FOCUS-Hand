#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch overwrite z_col with CMD_HIGH on first sustained upward trend:
- Detect first sustained upward trend in z_pos (z_col)
- Overwrite z_col[start_idx:] = CMD_HIGH
- Keep original values before start_idx unchanged
- If no trend found, keep the entire column unchanged

Usage:
  python tools/add_z_cmd_on_uptrend.py \
    --in-dir data/raw --pattern "*.csv" \
    --out-dir data/with_cmd --cmd-high 0.15 --cmd-low 0.0 \
    --hz 50 --min-run-sec 0.30 --v-thr-mult 5.0 --smooth-alpha 0.2

Notes:
- If your CSV has a timestamp column ('t' or 'timestamp'), you can omit --hz;
  the script will try to infer sampling rate.
- As of this version, --cmd-low is IGNORED (kept only for CLI compatibility).
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd

def ema(x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    y = np.array(x, dtype=float, copy=True)
    for i in range(1, len(y)):
        y[i] = alpha * y[i] + (1 - alpha) * y[i - 1]
    return y

def robust_slope_threshold(v: np.ndarray, v_thr_mult: float, fallback: float = 1e-6) -> float:
    """MAD-based robust threshold for slope."""
    med = np.median(v)
    mad = np.median(np.abs(v - med))
    thr = v_thr_mult * (mad if mad > 0 else fallback)
    return max(thr, fallback)

def infer_hz(df: pd.DataFrame, default_hz: float = 50.0) -> float:
    """Try to infer sampling rate from 't' or 'timestamp' (seconds)."""
    for col in ["t", "timestamp", "time", "sec"]:
        if col in df.columns:
            t = df[col].to_numpy(dtype=float)
            if len(t) >= 3:
                dt = np.diff(t)
                dt = dt[np.isfinite(dt) & (dt > 0)]
                if len(dt) > 0:
                    Hz = 1.0 / np.median(dt)
                    return float(Hz)
    return default_hz

def detect_uptrend_start(z: np.ndarray,
                         hz: float,
                         smooth_alpha: float,
                         v_thr_mult: float,
                         slope_thr_abs: float | None,
                         min_run_sec: float) -> int | None:
    """
    Return index of first sustained upward trend or None if not found.
    Upward = positive slope after smoothing, sustained for min_run_sec.
    """
    if len(z) < 3:
        return None

    z_s = ema(z, smooth_alpha) if smooth_alpha > 0 else z.astype(float)
    v = np.diff(z_s, prepend=z_s[0]) * hz  # approximate dz/dt

    # Threshold: absolute provided > MAD-based
    if slope_thr_abs is not None and slope_thr_abs > 0:
        thr = slope_thr_abs
    else:
        thr = robust_slope_threshold(v, v_thr_mult=v_thr_mult)

    min_run = max(1, int(round(min_run_sec * hz)))
    count = 0
    for i in range(len(v)):
        if v[i] > thr:
            count += 1
            if count >= min_run:
                # trend started at (i - min_run + 1)
                return i - min_run + 1
        else:
            count = 0
    return None

def process_file(path: str,
                 out_path: str,
                 z_col: str = "hand_z",
                 cmd_low: float = 0.0,            # kept for CLI compatibility; IGNORED
                 cmd_high: float = 0.15,
                 hz: float | None = None,
                 min_run_sec: float = 0.30,
                 v_thr_mult: float = 5.0,
                 slope_thr_abs: float | None = None,
                 smooth_alpha: float = 0.2,
                 overwrite: bool = False) -> bool:
    if not os.path.exists(path):
        print(f"[WARN] File not found: {path}")
        return False

    df = pd.read_csv(path)
    if z_col not in df.columns:
        print(f"[WARN] '{z_col}' not in columns for {path} -> skip")
        return False

    if os.path.exists(out_path) and not overwrite:
        print(f"[SKIP] Exists: {out_path}")
        return True

    z = df[z_col].to_numpy(dtype=float)

    # Infer Hz if not provided
    if not hz or hz <= 0:
        hz_used = infer_hz(df, default_hz=50.0)
    else:
        hz_used = hz

    start_idx = detect_uptrend_start(
        z=z,
        hz=hz_used,
        smooth_alpha=smooth_alpha,
        v_thr_mult=v_thr_mult,
        slope_thr_abs=slope_thr_abs,
        min_run_sec=min_run_sec,
    )

    # --- Changed behavior: overwrite original z_col from start_idx onward ---
    if start_idx is not None and 0 <= start_idx < len(df):
        z_new = z.copy()
        z_new[start_idx:] = cmd_high
        df[z_col] = z_new
        changed = True
    else:
        # No trend found: keep original column unchanged
        changed = False

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[OK] {os.path.basename(path)} -> {os.path.basename(out_path)} | "
          f"start_idx={start_idx} | changed={changed} | Hz≈{hz_used:.2f}")
    return True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="Input directory containing CSVs")
    ap.add_argument("--pattern", default="*.csv", help="Glob pattern, e.g. '*.csv'")
    ap.add_argument("--out-dir", required=True, help="Output directory for modified CSVs")
    ap.add_argument("--z-col", default="hand_z", help="Column name to overwrite on uptrend")
    ap.add_argument("--cmd-high", type=float, default=0.15, help="Value to overwrite with from trend start to end")
    ap.add_argument("--cmd-low",  type=float, default=0.0, help="[IGNORED] kept for CLI compatibility")
    ap.add_argument("--hz", type=float, default=0.0, help="Sampling rate; 0 = auto-infer from time column")
    ap.add_argument("--min-run-sec", type=float, default=0.30, help="Min duration slope must stay positive & above threshold")
    ap.add_argument("--v-thr-mult", type=float, default=5.0, help="Slope threshold = mult * MAD(dz/dt); ignored if --slope-thr-abs is set")
    ap.add_argument("--slope-thr-abs", type=float, default=None, help="Absolute slope threshold (z_units/sec). Overrides v-thr-mult")
    ap.add_argument("--smooth-alpha", type=float, default=0.2, help="EMA smoothing alpha in [0,1]; 0=off")
    ap.add_argument("--suffix", default="_with_zcmd", help="Filename suffix before .csv")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs in out-dir")
    args = ap.parse_args()

    in_glob = os.path.join(args.in_dir, args.pattern)
    files = sorted(glob.glob(in_glob))
    if not files:
        print(f"[WARN] No files match: {in_glob}")
        return

    for f in files:
        base = os.path.basename(f)
        name, ext = os.path.splitext(base)
        out_name = f"{name}{args.suffix}{ext}"
        out_path = os.path.join(args.out_dir, out_name)
        process_file(
            path=f,
            out_path=out_path,
            z_col=args.z_col,
            cmd_low=args.cmd_low,          # ignored
            cmd_high=args.cmd_high,
            hz=args.hz,
            min_run_sec=args.min_run_sec,
            v_thr_mult=args.v_thr_mult,
            slope_thr_abs=args.slope_thr_abs,
            smooth_alpha=args.smooth_alpha,
            overwrite=args.overwrite,
        )

if __name__ == "__main__":
    main()

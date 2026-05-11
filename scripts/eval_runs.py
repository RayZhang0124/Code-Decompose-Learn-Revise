import os
import glob
import json
import argparse
import datetime as dt
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import numpy as np


# -----------------------
# metrics
# -----------------------
def _safe_div(a, b, eps=1e-8):
    return a / (np.abs(b) + eps)

def mae(y, yhat):
    return float(np.mean(np.abs(yhat - y)))

def mse(y, yhat):
    return float(np.mean((yhat - y) ** 2))

def rmse(y, yhat):
    return float(np.sqrt(np.mean((yhat - y) ** 2)))

def mape(y, yhat):
    # percentage; robust to near-zeros
    return float(np.mean(np.abs(_safe_div(yhat - y, y))) * 100.0)

def smape(y, yhat):
    # percentage
    denom = (np.abs(y) + np.abs(yhat) + 1e-8)
    return float(np.mean(2.0 * np.abs(yhat - y) / denom) * 100.0)

METRIC_FUNCS = {
    "MAE": mae,
    "MSE": mse,
    "RMSE": rmse,
    "MAPE": mape,
    "sMAPE": smape,
}

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    # ensure float64 for stable metrics
    y = np.asarray(y_true, dtype=np.float64)
    yh = np.asarray(y_pred, dtype=np.float64)
    return {k: f(y, yh) for k, f in METRIC_FUNCS.items()}


# -----------------------
# io
# -----------------------
def load_npz_outputs(path: str) -> Dict[str, np.ndarray]:
    pack = np.load(path, allow_pickle=False)
    out = {k: pack[k] for k in pack.files}
    return out

def normalize_shapes(arr: np.ndarray) -> np.ndarray:
    """
    Expected shapes: [N,H,1] or [N,H] or [N,H,C]
    Return: [N,H,C]
    """
    a = np.asarray(arr)
    if a.ndim == 2:
        a = a[:, :, None]
    elif a.ndim == 3:
        pass
    else:
        raise ValueError(f"Unexpected ndim={a.ndim}, shape={a.shape}")
    return a

def find_runs(runs_root: str) -> List[Tuple[str, str, str]]:
    """
    Return list of (dataset, model_name, split_npz_path) for each split file found.
    We later group by dataset/model.
    """
    pat = os.path.join(runs_root, "*", "*", "*_outputs.npz")
    files = glob.glob(pat)
    items = []
    for fp in files:
        # runs/<dataset>/<model>/<split>_outputs.npz
        parts = fp.replace("\\", "/").split("/")
        if len(parts) < 4:
            continue
        dataset = parts[-3]
        model = parts[-2]
        items.append((dataset, model, fp))
    return items

def parse_split_from_filename(path: str) -> str:
    base = os.path.basename(path)
    # val_outputs.npz / test_outputs.npz
    return base.split("_")[0]


# -----------------------
# reporting
# -----------------------
def to_csv(rows: List[Dict], out_path: str):
    if not rows:
        return
    keys = sorted(rows[0].keys())
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")

def print_table(rows: List[Dict], cols: List[str], max_rows: int = 60):
    # simple console table (no pandas dependency)
    if not rows:
        print("[eval] no rows")
        return
    show = rows[:max_rows]
    widths = {c: max(len(c), max(len(f"{r.get(c,'')}") for r in show)) for c in cols}
    line = " | ".join(c.ljust(widths[c]) for c in cols)
    print(line)
    print("-" * len(line))
    for r in show:
        print(" | ".join(f"{r.get(c,'')}".ljust(widths[c]) for c in cols))
    if len(rows) > max_rows:
        print(f"... ({len(rows) - max_rows} more rows)")


# -----------------------
# main eval
# -----------------------
def eval_one_npz(npz_path: str) -> Dict[str, Dict[str, float]]:
    pack = load_npz_outputs(npz_path)
    split = parse_split_from_filename(npz_path)

    gt = normalize_shapes(pack["gt"])
    pred_base = normalize_shapes(pack["pred_base"])

    out = {}
    out["base"] = compute_metrics(gt, pred_base)

    if "pred_pir" in pack:
        pred_pir = normalize_shapes(pack["pred_pir"])
        out["pir"] = compute_metrics(gt, pred_pir)
        out["delta"] = {k: out["pir"][k] - out["base"][k] for k in out["base"].keys()}
    return {split: out}


def main():
    ap = argparse.ArgumentParser("Evaluate runs/<dataset>/<model>/*_outputs.npz")
    ap.add_argument("--runs_root", type=str, default="runs")
    ap.add_argument("--out_dir", type=str, default=None, help="default: runs/_eval")
    ap.add_argument("--select_metric", type=str, default="test_pir_RMSE",
                    help="used to pick best per dataset; e.g. test_base_RMSE, test_pir_RMSE")
    ap.add_argument("--only_dataset", type=str, default=None)
    ap.add_argument("--only_model_contains", type=str, default=None,
                    help="filter: model_name contains substring")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.runs_root, "_eval")
    os.makedirs(out_dir, exist_ok=True)

    items = find_runs(args.runs_root)
    # group by (dataset, model)
    groups: Dict[Tuple[str, str], Dict[str, str]] = {}
    for dataset, model, fp in items:
        if args.only_dataset and dataset != args.only_dataset:
            continue
        if args.only_model_contains and (args.only_model_contains not in model):
            continue
        key = (dataset, model)
        groups.setdefault(key, {})
        split = parse_split_from_filename(fp)
        groups[key][split] = fp

    rows = []
    for (dataset, model), split_map in sorted(groups.items()):
        row = {"dataset": dataset, "model": model}
        for split, fp in split_map.items():
            res = eval_one_npz(fp)[split]
            for flavor in ["base", "pir"]:
                if flavor not in res:
                    continue
                for m in METRIC_FUNCS.keys():
                    row[f"{split}_{flavor}_{m}"] = round(res[flavor][m], 6)
            if "delta" in res:
                for m in METRIC_FUNCS.keys():
                    row[f"{split}_delta_{m}"] = round(res["delta"][m], 6)
        rows.append(row)

    # sort rows for readable print: by dataset then selected metric (if exists)
    sel = args.select_metric
    def sort_key(r):
        v = r.get(sel, None)
        v = float(v) if v is not None else 1e18
        return (r["dataset"], v, r["model"])
    rows_sorted = sorted(rows, key=sort_key)

    # print
    cols = ["dataset", "model", sel]
    # also add common metrics if exist
    for extra in ["test_base_RMSE", "test_pir_RMSE", "test_delta_RMSE",
                  "val_base_RMSE", "val_pir_RMSE", "val_delta_RMSE"]:
        if any(extra in r for r in rows_sorted):
            cols.append(extra)
    print_table(rows_sorted, cols=cols, max_rows=120)

    # write csv
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(out_dir, f"metrics_{ts}.csv")
    to_csv(rows_sorted, csv_path)
    print(f"[eval] saved csv -> {csv_path}")

    # pick best per dataset
    best = {}
    for r in rows_sorted:
        d = r["dataset"]
        if sel not in r:
            continue
        if d not in best:
            best[d] = r
        else:
            if float(r[sel]) < float(best[d][sel]):
                best[d] = r

    best_path = os.path.join(out_dir, f"best_{ts}.json")
    with open(best_path, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)
    print(f"[eval] saved best per dataset -> {best_path}")


if __name__ == "__main__":
    main()

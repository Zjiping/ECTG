"""
Zero-retraining post-hoc diagnostic suite for simplified upgraded ECTRG checkpoints.

Runs three inference-only analyses on the test split (no retraining required):
  1. Gate & Innovation Calibration: correlates learned scalar gate `g` and
     innovation norm `||d||` with per-event empirical text gain (with-text vs.
     no-text bypass on the identical weights), with quartile breakdowns.
  2. Identical-Text Cross-Context Analysis: measures `gate` and `innov_norm`
     dispersion for identical recurring texts across distinct structured histories
     and exports concrete high-gate vs. low-gate case studies.
  3. Test-Time Corruption & Missingness Stress Test: evaluates RMSE, ACC, mean
     `gate`, and mean `innov_norm` under progressive random text shuffling (noise)
     and text dropping (missing).
"""

import argparse
import collections
import copy
import json
import math
import os
import random
import warnings
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_NO_WARNINGS"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as F

from config import Config
from dataset import build_multiloader
from model import EventPredictionModel
from utils import set_seed


def _rankdata(arr: np.ndarray) -> np.ndarray:
    """Pure-NumPy average-tie ranking (avoids requiring scipy)."""
    arr = np.asarray(arr, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_vals = arr[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3:
        return float("nan")
    rx = _rankdata(x)
    ry = _rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))
    if denom < 1e-12:
        return 0.0
    return float((rx * ry).sum() / denom)


def _move_batch(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


@torch.no_grad()
def collect_detailed_outputs(model, loader, device, force_disable_text: bool = False):
    model.eval()
    records = []
    for batch in loader:
        batch = _move_batch(batch, device)
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            seq_results = model.predict_detailed(batch, force_disable_text=force_disable_text)
        records.extend(seq_results)
    return records


def flatten_records(records):
    all_logits = []
    all_pred_dt = []
    all_target_type = []
    all_target_dt = []
    all_curr_type = []
    all_prev_type = []
    all_curr_dt = []
    all_gate = []
    all_innov_norm = []
    all_valid_text = []
    all_texts = []

    for rec in records:
        all_logits.append(rec["pred_logits"])
        all_pred_dt.append(rec["pred_dt"])
        all_target_type.append(rec["target_type"])
        all_target_dt.append(rec["target_dt"])
        all_curr_type.append(rec["curr_type"])
        all_prev_type.append(rec["prev_type"])
        all_curr_dt.append(rec["curr_dt"])
        all_gate.append(rec["gate"])
        all_innov_norm.append(rec["innov_norm"])
        all_valid_text.append(rec["valid_text"])
        all_texts.extend(rec["texts"])

    return {
        "pred_logits": torch.cat(all_logits, dim=0),
        "pred_dt": torch.cat(all_pred_dt, dim=0),
        "target_type": torch.cat(all_target_type, dim=0),
        "target_dt": torch.cat(all_target_dt, dim=0),
        "curr_type": torch.cat(all_curr_type, dim=0),
        "prev_type": torch.cat(all_prev_type, dim=0),
        "curr_dt": torch.cat(all_curr_dt, dim=0),
        "gate": torch.cat(all_gate, dim=0).numpy(),
        "innov_norm": torch.cat(all_innov_norm, dim=0).numpy(),
        "valid_text": torch.cat(all_valid_text, dim=0).numpy(),
        "texts": all_texts,
    }


def analyze_gate_gain_calibration(full_flat, bypass_flat, n_bins: int = 4):
    target_type = full_flat["target_type"]
    target_dt = full_flat["target_dt"]

    ce_full = F.cross_entropy(full_flat["pred_logits"], target_type, reduction="none").numpy()
    ce_bypass = F.cross_entropy(bypass_flat["pred_logits"], target_type, reduction="none").numpy()
    delta_ce = ce_bypass - ce_full  # Positive => text improved type NLL

    acc_full = (full_flat["pred_logits"].argmax(dim=-1) == target_type).float().numpy()
    acc_bypass = (bypass_flat["pred_logits"].argmax(dim=-1) == target_type).float().numpy()
    delta_acc = acc_full - acc_bypass

    se_full = ((full_flat["pred_dt"] - target_dt) ** 2).numpy()
    se_bypass = ((bypass_flat["pred_dt"] - target_dt) ** 2).numpy()
    delta_se = se_bypass - se_full  # Positive => text reduced squared time error

    mask = full_flat["valid_text"].astype(bool)
    gate = full_flat["gate"][mask]
    innov = full_flat["innov_norm"][mask]
    d_ce = delta_ce[mask]
    d_acc = delta_acc[mask]
    d_se = delta_se[mask]

    def _bin_stats(vals, label):
        if vals.size < n_bins:
            return []
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(vals, quantiles)
        bins = []
        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            if b == n_bins - 1:
                sel = (vals >= lo) & (vals <= hi)
            else:
                sel = (vals >= lo) & (vals < hi)
            if not np.any(sel):
                continue
            bins.append({
                "bin": f"Q{b + 1}",
                "metric_label": label,
                "count": int(sel.sum()),
                "value_mean": float(vals[sel].mean()),
                "mean_delta_type_nll": float(d_ce[sel].mean()),
                "mean_delta_acc_pct": float(d_acc[sel].mean() * 100.0),
                "mean_delta_time_se": float(d_se[sel].mean()),
                "mean_gate": float(gate[sel].mean()),
                "mean_innov_norm": float(innov[sel].mean()),
            })
        return bins

    overall = {
        "num_events": int(len(target_type)),
        "num_valid_text_events": int(mask.sum()),
        "with_text_acc_pct": float(acc_full.mean() * 100.0),
        "with_text_rmse": float(math.sqrt(se_full.mean())),
        "bypass_no_text_acc_pct": float(acc_bypass.mean() * 100.0),
        "bypass_no_text_rmse": float(math.sqrt(se_bypass.mean())),
        "mean_gate": float(gate.mean()) if gate.size else 0.0,
        "std_gate": float(gate.std()) if gate.size else 0.0,
        "mean_innov_norm": float(innov.mean()) if innov.size else 0.0,
        "std_innov_norm": float(innov.std()) if innov.size else 0.0,
        "spearman_gate_vs_delta_type_nll": spearman_corr(gate, d_ce),
        "spearman_innov_vs_delta_type_nll": spearman_corr(innov, d_ce),
        "spearman_innov_vs_gate": spearman_corr(innov, gate),
        "spearman_gate_vs_delta_time_se": spearman_corr(gate, d_se),
        "gate_quartiles": _bin_stats(gate, "gate"),
        "innov_quartiles": _bin_stats(innov, "innov_norm"),
    }
    return overall, delta_ce, delta_se


def analyze_same_text_variation(full_flat, delta_ce, delta_se, min_freq: int = 5, top_k: int = 10):
    groups = collections.defaultdict(list)
    for idx, txt in enumerate(full_flat["texts"]):
        if not full_flat["valid_text"][idx]:
            continue
        clean = txt.strip()
        if clean:
            groups[clean].append(idx)

    recurring = []
    for txt, idxs in groups.items():
        if len(idxs) < min_freq:
            continue
        idx_arr = np.array(idxs, dtype=np.int64)
        gv = full_flat["gate"][idx_arr]
        inn = full_flat["innov_norm"][idx_arr]

        hi_pos = int(idx_arr[int(np.argmax(gv))])
        lo_pos = int(idx_arr[int(np.argmin(gv))])

        recurring.append({
            "text_preview": txt[:180] + ("..." if len(txt) > 180 else ""),
            "count": len(idxs),
            "gate_mean": float(gv.mean()),
            "gate_std": float(gv.std()),
            "gate_range": float(gv.max() - gv.min()),
            "innov_norm_mean": float(inn.mean()),
            "innov_norm_std": float(inn.std()),
            "innov_norm_range": float(inn.max() - inn.min()),
            "high_gate_example": {
                "prev_type": int(full_flat["prev_type"][hi_pos].item()),
                "curr_type": int(full_flat["curr_type"][hi_pos].item()),
                "curr_dt": float(full_flat["curr_dt"][hi_pos].item()),
                "gate": float(full_flat["gate"][hi_pos]),
                "innov_norm": float(full_flat["innov_norm"][hi_pos]),
                "delta_type_nll": float(delta_ce[hi_pos]),
                "delta_time_se": float(delta_se[hi_pos]),
            },
            "low_gate_example": {
                "prev_type": int(full_flat["prev_type"][lo_pos].item()),
                "curr_type": int(full_flat["curr_type"][lo_pos].item()),
                "curr_dt": float(full_flat["curr_dt"][lo_pos].item()),
                "gate": float(full_flat["gate"][lo_pos]),
                "innov_norm": float(full_flat["innov_norm"][lo_pos]),
                "delta_type_nll": float(delta_ce[lo_pos]),
                "delta_time_se": float(delta_se[lo_pos]),
            },
        })

    recurring.sort(key=lambda x: x["gate_range"], reverse=True)
    summary = {
        "min_freq": min_freq,
        "num_recurring_unique_texts": len(recurring),
        "mean_within_text_gate_std": float(np.mean([r["gate_std"] for r in recurring])) if recurring else 0.0,
        "mean_within_text_gate_range": float(np.mean([r["gate_range"] for r in recurring])) if recurring else 0.0,
        "mean_within_text_innov_std": float(np.mean([r["innov_norm_std"] for r in recurring])) if recurring else 0.0,
        "mean_within_text_innov_range": float(np.mean([r["innov_norm_range"] for r in recurring])) if recurring else 0.0,
        "top_case_studies": recurring[:top_k],
    }
    return summary


@torch.no_grad()
def run_corruption_stress_test(model, loader, device, ratios, seed: int = 1037):
    """Evaluate zero-retraining resilience to test-time text shuffling and missingness."""
    model.eval()
    cached_batches = []
    text_pool = []
    for batch in loader:
        cached_batches.append(batch)
        for seq_texts in batch["texts"]:
            for t in seq_texts:
                if t.strip() != "":
                    text_pool.append(t)

    if not text_pool:
        return {"shuffle": [], "drop": []}

    results = {"shuffle": [], "drop": []}
    for mode in ["shuffle", "drop"]:
        for ratio in ratios:
            rng = random.Random(seed + int(ratio * 1000) + (0 if mode == "shuffle" else 999))
            total_l2 = 0.0
            total_correct = 0
            total_events = 0
            gate_sum = 0.0
            innov_sum = 0.0
            valid_count = 0

            for batch in cached_batches:
                perturbed = copy.copy(batch)
                new_texts = []
                for seq_texts in batch["texts"]:
                    seq_out = []
                    for t in seq_texts:
                        if t.strip() != "" and rng.random() < ratio:
                            if mode == "drop":
                                seq_out.append("")
                            else:
                                seq_out.append(rng.choice(text_pool))
                        else:
                            seq_out.append(t)
                    new_texts.append(seq_out)
                perturbed["texts"] = new_texts
                perturbed = _move_batch(perturbed, device)

                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    detailed = model.predict_detailed(perturbed, force_disable_text=False)

                for rec in detailed:
                    preds = rec["pred_logits"].argmax(dim=-1)
                    total_correct += int((preds == rec["target_type"]).sum().item())
                    total_events += int(rec["target_type"].numel())
                    total_l2 += float(((rec["pred_dt"] - rec["target_dt"]) ** 2).sum().item())

                    vmask = rec["valid_text"]
                    if vmask.any():
                        gate_sum += float(rec["gate"][vmask].sum().item())
                        innov_sum += float(rec["innov_norm"][vmask].sum().item())
                        valid_count += int(vmask.sum().item())

            rmse = math.sqrt(total_l2 / max(total_events, 1))
            acc = total_correct / max(total_events, 1) * 100.0
            results[mode].append({
                "ratio": float(ratio),
                "rmse": float(rmse),
                "acc_pct": float(acc),
                "mean_gate": float(gate_sum / max(valid_count, 1)) if valid_count > 0 else 0.0,
                "mean_innov_norm": float(innov_sum / max(valid_count, 1)) if valid_count > 0 else 0.0,
            })
    return results


def maybe_save_plots(report, out_dir: Path, prefix: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    saved = []

    # Plot 1: Gate & Innovation Norm calibration quartiles
    cal = report["gate_gain_calibration"]
    q_gate = cal.get("gate_quartiles", [])
    q_innov = cal.get("innov_quartiles", [])
    if q_gate:
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
        labels_g = [q["bin"] for q in q_gate]
        axes[0].bar(labels_g, [q["mean_delta_type_nll"] for q in q_gate], color="#2563EB")
        axes[0].set_title(f"Gate Quartiles (rho={cal['spearman_gate_vs_delta_type_nll']:.3f})")
        axes[0].set_xlabel("Residual Gate Quartile")
        axes[0].set_ylabel("Mean Type NLL Gain (nats)")
        axes[0].grid(axis="y", linestyle="--", alpha=0.4)

        if q_innov:
            labels_i = [q["bin"] for q in q_innov]
            axes[1].bar(labels_i, [q["mean_delta_type_nll"] for q in q_innov], color="#0D9488")
            axes[1].set_title(f"Innovation Norm Quartiles (rho={cal['spearman_innov_vs_delta_type_nll']:.3f})")
            axes[1].set_xlabel("Innovation Norm Quartile")
            axes[1].set_ylabel("Mean Type NLL Gain (nats)")
            axes[1].grid(axis="y", linestyle="--", alpha=0.4)

        fig.tight_layout()
        p1 = out_dir / f"{prefix}_gate_calibration.pdf"
        fig.savefig(p1)
        plt.close(fig)
        saved.append(str(p1))

    # Plot 2: Corruption & Missingness Stress Curves
    stress = report["corruption_stress_test"]
    if stress["shuffle"] and stress["drop"]:
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
        ratios = [x["ratio"] * 100 for x in stress["shuffle"]]
        axes[0].plot(ratios, [x["acc_pct"] for x in stress["shuffle"]], marker="o", label="Shuffled Noise")
        axes[0].plot(ratios, [x["acc_pct"] for x in stress["drop"]], marker="s", label="Missing Text")
        axes[0].axhline(cal["bypass_no_text_acc_pct"], linestyle="--", color="gray", label="No-Text Bypass")
        axes[0].set_xlabel("Corrupted / Missing Text (%)")
        axes[0].set_ylabel("ACC (%)")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, linestyle="--", alpha=0.4)

        axes[1].plot(ratios, [x["rmse"] for x in stress["shuffle"]], marker="o", label="Shuffled Noise")
        axes[1].plot(ratios, [x["rmse"] for x in stress["drop"]], marker="s", label="Missing Text")
        axes[1].axhline(cal["bypass_no_text_rmse"], linestyle="--", color="gray", label="No-Text Bypass")
        axes[1].set_xlabel("Corrupted / Missing Text (%)")
        axes[1].set_ylabel("RMSE")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, linestyle="--", alpha=0.4)

        fig.tight_layout()
        p2 = out_dir / f"{prefix}_stress_test.pdf"
        fig.savefig(p2)
        plt.close(fig)
        saved.append(str(p2))

    return saved


def main():
    parser = argparse.ArgumentParser(description="Zero-retraining ECTRG gate & innovation diagnostic suite.")
    parser.add_argument("-d", "--dataset", type=str, required=True, help="Single dataset name (e.g., weather, SCEDC, music, MIND).")
    parser.add_argument("--load_model_path", type=str, required=True, help="Path to trained model_weights.pth.")
    parser.add_argument("--data_config_path", type=str, default="./config/dataset.yaml")
    parser.add_argument("--model_config_path", type=str, default="./config/model.yaml")
    parser.add_argument("--gate_mode", type=str, default=None)
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--text_encoder_path", type=str, default=None)
    parser.add_argument("--type_embeddings_path", type=str, default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1037)
    parser.add_argument("--min_text_freq", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="./diagnostics")
    parser.add_argument("--skip_stress_test", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    full_data_config = Config.build_from_yaml_file(args.data_config_path)
    data_config = {args.dataset: full_data_config[args.dataset]}
    model_config = Config.build_from_yaml_file(args.model_config_path)
    model_config.gpu = args.gpu
    for attr in ["batch_size", "gate_mode", "model_path", "model_name", "text_encoder_path", "type_embeddings_path"]:
        if getattr(args, attr, None) is not None:
            setattr(model_config, attr, getattr(args, attr))

    type_embeddings_path = Path(model_config.type_embeddings_path) / "type_embeddings.pt"
    test_loader = build_multiloader(
        data_config,
        "test",
        model_config.batch_size,
        num_workers=0,
        type_embeddings_path=type_embeddings_path,
    )

    device = torch.device("cuda", model_config.gpu)
    model = EventPredictionModel(model_config, data_config, str(type_embeddings_path))
    ckpt = torch.load(args.load_model_path, weights_only=True, map_location="cpu")
    missing, unexpected = model.load_state_dict(ckpt, strict=False)
    print(f"Loaded checkpoint {args.load_model_path} (unexpected keys: {len(unexpected)})")

    print("[1/3] Running with-text and no-text-bypass forward passes for Gate & Innovation calibration...")
    full_records = collect_detailed_outputs(model, test_loader, device, force_disable_text=False)
    bypass_records = collect_detailed_outputs(model, test_loader, device, force_disable_text=True)
    full_flat = flatten_records(full_records)
    bypass_flat = flatten_records(bypass_records)

    calibration, delta_ce, delta_se = analyze_gate_gain_calibration(full_flat, bypass_flat)

    print("[2/3] Analyzing identical-text cross-context gate & innovation dispersion...")
    same_text = analyze_same_text_variation(full_flat, delta_ce, delta_se, min_freq=args.min_text_freq)

    if args.skip_stress_test:
        stress = {"shuffle": [], "drop": []}
    else:
        print("[3/3] Running test-time corruption & missingness stress test...")
        stress = run_corruption_stress_test(
            model, test_loader, device, ratios=[0.0, 0.25, 0.50, 0.75, 1.0], seed=args.seed
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.dataset}_{getattr(model_config, 'gate_mode', 'full')}"
    report = {
        "dataset": args.dataset,
        "gate_mode": getattr(model_config, "gate_mode", "full"),
        "checkpoint": args.load_model_path,
        "gate_gain_calibration": calibration,
        "same_text_analysis": same_text,
        "corruption_stress_test": stress,
    }
    json_path = out_dir / f"{prefix}_diagnostics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    plot_paths = maybe_save_plots(report, out_dir, prefix)
    print(f"Saved diagnostics JSON -> {json_path}")
    for pp in plot_paths:
        print(f"Saved diagnostic plot -> {pp}")

    print("\n=== Diagnostic Summary ===")
    print(f"With-Text  ACC={calibration['with_text_acc_pct']:.2f}%  RMSE={calibration['with_text_rmse']:.4f}")
    print(f"Bypass     ACC={calibration['bypass_no_text_acc_pct']:.2f}%  RMSE={calibration['bypass_no_text_rmse']:.4f}")
    print(f"Spearman(g, delta_type_NLL)      = {calibration['spearman_gate_vs_delta_type_nll']:.4f}")
    print(f"Spearman(||d||, delta_type_NLL)  = {calibration['spearman_innov_vs_delta_type_nll']:.4f}")
    print(f"Spearman(||d||, g)               = {calibration['spearman_innov_vs_gate']:.4f}")
    print(f"Spearman(g, delta_time_SE)       = {calibration['spearman_gate_vs_delta_time_se']:.4f}")
    print(
        f"Recurring texts (n>={args.min_text_freq}): {same_text['num_recurring_unique_texts']} unique, "
        f"mean within-text g range={same_text['mean_within_text_gate_range']:.4f}, "
        f"||d|| range={same_text['mean_within_text_innov_range']:.4f}"
    )

    shuf_50 = next((x["acc_pct"] for x in stress["shuffle"] if abs(x["ratio"] - 0.5) < 1e-6), None)
    drop_50 = next((x["acc_pct"] for x in stress["drop"] if abs(x["ratio"] - 0.5) < 1e-6), None)
    if shuf_50 is not None and drop_50 is not None:
        print(f"ACC @ 50% shuffled noise (%)     = {shuf_50:.2f}")
        print(f"ACC @ 50% missing text (%)       = {drop_50:.2f}")

    print("\n=== Paper Table 4 (tab:diagnostics) Summary ===")
    print(f"rho(g, delta_type_NLL)           : {calibration['spearman_gate_vs_delta_type_nll']:.3f}")
    print(f"rho(||d||, delta_type_NLL)       : {calibration['spearman_innov_vs_delta_type_nll']:.3f}")
    print(f"Same-text mean g range           : {same_text['mean_within_text_gate_range']:.3f}")
    print(f"Same-text mean ||d|| range       : {same_text['mean_within_text_innov_range']:.3f}")
    print(f"ACC @ 50% shuffled noise (%)     : {f'{shuf_50:.2f}' if shuf_50 is not None else 'N/A'}")
    print(f"ACC @ 50% missing text (%)       : {f'{drop_50:.2f}' if drop_50 is not None else 'N/A'}")


if __name__ == "__main__":
    main()

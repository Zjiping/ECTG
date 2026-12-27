"""Measure each selected event's text contribution by masking only that event.

The original diagnose_gates.py compares all-text with all-text-removed histories.
That mixes the effect of earlier texts into the gain attributed to the current
gate. Here each sampled sequence is evaluated twice with the same weights and
structured history; the second pass removes exactly one current event text.
"""

import argparse
import contextlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from config import Config
from dataset import build_multiloader
from diagnose_gates import spearman_corr
from model import EventPredictionModel
from utils import set_seed


def summarize(records):
    gate = np.asarray([r["gate"] for r in records], dtype=float)
    innovation = np.asarray([r["innov_norm"] for r in records], dtype=float)
    gain = np.asarray([r["delta_type_nll"] for r in records], dtype=float)
    order = np.argsort(gate)
    quartiles = []
    for number, indices in enumerate(np.array_split(order, 4), start=1):
        if len(indices):
            quartiles.append({
                "quartile": number,
                "count": int(len(indices)),
                "mean_gate": float(gate[indices].mean()),
                "mean_local_delta_type_nll": float(gain[indices].mean()),
                "fraction_text_helpful": float((gain[indices] > 0).mean()),
            })
    return {
        "num_events": len(records),
        "mean_local_delta_type_nll": float(gain.mean()),
        "fraction_text_helpful": float((gain > 0).mean()),
        "spearman_gate_vs_local_gain": spearman_corr(gate, gain),
        "spearman_innovation_vs_local_gain": spearman_corr(innovation, gain),
        "gate_quartiles": quartiles,
    }


@torch.no_grad()
def collect_local_effects(model, loader, device, max_events, seed):
    rng = random.Random(seed)
    model.eval()
    records = []
    for batch in loader:
        if len(records) >= max_events:
            break
        mask = batch["batch_non_pad_mask"]
        chosen = {}
        for row, texts in enumerate(batch["texts"]):
            candidates = [pos for pos, text in enumerate(texts[:-1])
                          if mask[row, pos] and text.strip()]
            if candidates and len(records) + len(chosen) < max_events:
                chosen[row] = rng.choice(candidates)
        if not chosen:
            continue

        moved = {key: value.to(device) if isinstance(value, torch.Tensor) else value
                 for key, value in batch.items()}
        altered = dict(moved)
        altered["texts"] = [list(texts) for texts in moved["texts"]]
        for row, pos in chosen.items():
            altered["texts"][row][pos] = ""

        autocast = (torch.cuda.amp.autocast(dtype=torch.bfloat16)
                    if device.type == "cuda" else contextlib.nullcontext())
        with autocast:
            full = model.predict_detailed(moved)
            masked = model.predict_detailed(altered)

        # predict_detailed omits sequences without a next-event target.
        active_rows = [row for row in range(mask.shape[0]) if mask[row, :-1].any()]
        if len(full) != len(active_rows) or len(masked) != len(active_rows):
            raise RuntimeError("Detailed prediction rows do not align with the batch.")
        for record_index, row in enumerate(active_rows):
            if row not in chosen:
                continue
            pos = chosen[row]
            valid_positions = torch.nonzero(mask[row, :-1], as_tuple=False).flatten()
            local_index = torch.nonzero(valid_positions == pos, as_tuple=False).item()
            before, after = full[record_index], masked[record_index]
            target = before["target_type"][local_index:local_index + 1]
            clean_nll = F.cross_entropy(
                before["pred_logits"][local_index:local_index + 1], target
            ).item()
            masked_nll = F.cross_entropy(
                after["pred_logits"][local_index:local_index + 1], target
            ).item()
            records.append({
                "gate": float(before["gate"][local_index]),
                "innov_norm": float(before["innov_norm"][local_index]),
                "delta_type_nll": masked_nll - clean_nll,
                "clean_type_nll": clean_nll,
                "masked_type_nll": masked_nll,
                "current_type": int(before["curr_type"][local_index]),
                "text": before["texts"][local_index],
            })
    if not records:
        raise RuntimeError("No events with valid text and a next-event target were found.")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-d", "--dataset", required=True)
    parser.add_argument("--load_model_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--model_path", default="./LLM/")
    parser.add_argument("--model_name", default="deepseek-7b")
    parser.add_argument("--text_encoder_path", default="./bert")
    parser.add_argument("--type_embeddings_path", default="./embed")
    parser.add_argument("--model_config_path", default="./config/model.yaml")
    parser.add_argument("--data_config_path", default="./config/dataset.yaml")
    parser.add_argument("--gate_mode", choices=["full", "linear_scalar"], required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_events", type=int, default=256)
    args = parser.parse_args()
    if args.max_events <= 0 or args.batch_size <= 0:
        parser.error("max_events and batch_size must be positive")

    set_seed(args.seed)
    data_config_all = Config.build_from_yaml_file(args.data_config_path)
    data_config = {args.dataset: data_config_all[args.dataset]}
    model_config = Config.build_from_yaml_file(args.model_config_path)
    for key in ("model_path", "model_name", "text_encoder_path", "type_embeddings_path",
                "gate_mode", "gpu"):
        setattr(model_config, key, getattr(args, key))
    model_config.model_path = model_config.model_path.rstrip("/") + "/"

    embeddings = Path(args.type_embeddings_path) / "type_embeddings.pt"
    loader = build_multiloader(data_config, "test", args.batch_size,
                               num_workers=0, type_embeddings_path=embeddings)
    # Draw sequences across the entire test split, not only its first batches.
    order = list(range(len(loader.dataset)))
    random.Random(args.seed).shuffle(order)
    loader = DataLoader(Subset(loader.dataset, order), batch_size=args.batch_size,
                        shuffle=False, collate_fn=loader.collate_fn,
                        num_workers=0, pin_memory=True)
    device = torch.device("cuda", args.gpu)
    model = EventPredictionModel(model_config, data_config, str(embeddings))
    checkpoint = torch.load(args.load_model_path, weights_only=True, map_location="cpu")
    _, unexpected = model.load_state_dict(checkpoint, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected[:10]}")
    records = collect_local_effects(model, loader, device, args.max_events, args.seed)
    report = {
        "dataset": args.dataset,
        "gate_mode": args.gate_mode,
        "seed": args.seed,
        "checkpoint": args.load_model_path,
        "intervention": "Remove exactly one event text per sampled sequence; keep its preceding texts.",
        "summary": summarize(records),
        "events": records,
    }
    output = Path(args.output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as target:
        json.dump(report, target, indent=2, ensure_ascii=False)
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

"""Train and evaluate GCN, GAT, GATv2, and GraphSAGE on directed prerequisite graphs."""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from config import MODEL_NAMES, SEED, get_dataset_config, list_dataset_ids
from models import PrerequisiteGNN


def set_seed(seed: int = SEED) -> None:
    """Fix all random seeds for reproducible splits and model initialization."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_edges_as_indices(edges_path: Path, id_to_idx: dict[str, int]) -> list[tuple[int, int]]:
    """Read directed edges from CSV and map node IDs to integer indices."""
    edges: list[tuple[int, int]] = []
    with edges_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            u = id_to_idx[row["source_id"].strip()]
            v = id_to_idx[row["target_id"].strip()]
            edges.append((u, v))
    return edges


def build_negative_edges(
    pos_edges: list[tuple[int, int]],
    all_pos_set: set[tuple[int, int]],
    num_nodes: int,
    rng: random.Random,
) -> list[tuple[int, int]]:
    """Generate balanced 50% reversed hard negatives (B, A) and 50% random negatives (A, C)."""
    neg_edges: list[tuple[int, int]] = []
    used: set[tuple[int, int]] = set()
    half = len(pos_edges) // 2

    indices = list(range(len(pos_edges)))
    rng.shuffle(indices)

    # First 50%: reversed hard negative pairs (v, u)
    for idx in indices[:half]:
        u, v = pos_edges[idx]
        cand = (v, u)
        if cand not in all_pos_set and cand not in used:
            neg_edges.append(cand)
            used.add(cand)

    # Remaining slots up to len(pos_edges): random non-edges
    while len(neg_edges) < len(pos_edges):
        a = rng.randrange(num_nodes)
        b = rng.randrange(num_nodes)
        if a != b and (a, b) not in all_pos_set and (a, b) not in used:
            neg_edges.append((a, b))
            used.add((a, b))

    return neg_edges


def evaluate_split(
    model: PrerequisiteGNN,
    x: torch.Tensor,
    train_edge_index: torch.Tensor,
    pos_edges: list[tuple[int, int]],
    neg_edges: list[tuple[int, int]],
    device: torch.device,
    threshold: float | None = None,
) -> tuple[dict[str, float], float, bool]:
    """Compute AUC, AP, F1, Direction Accuracy, and asymmetry check without test leakage."""
    model.eval()
    with torch.no_grad():
        z = model.encode(x, train_edge_index)

        all_pairs = pos_edges + neg_edges
        labels = np.array([1] * len(pos_edges) + [0] * len(neg_edges), dtype=np.int64)
        pair_tensor = torch.tensor(all_pairs, dtype=torch.long, device=device).t().contiguous()
        probs = model.predict_proba(z, pair_tensor).cpu().numpy()

        pos_tensor = torch.tensor(pos_edges, dtype=torch.long, device=device).t().contiguous()
        rev_edges = [(v, u) for u, v in pos_edges]
        rev_tensor = torch.tensor(rev_edges, dtype=torch.long, device=device).t().contiguous()

        p_fwd = model.predict_proba(z, pos_tensor).cpu().numpy()
        p_rev = model.predict_proba(z, rev_tensor).cpu().numpy()

    auc = float(roc_auc_score(labels, probs))
    ap = float(average_precision_score(labels, probs))
    dir_acc = float(np.mean(p_fwd > p_rev))
    max_sym_diff = float(np.max(np.abs(p_fwd - p_rev)))
    asymmetry_verified = bool(max_sym_diff > 1e-4)

    if threshold is None:
        best_f1 = -1.0
        best_thr = 0.5
        for cand_thr in np.arange(0.30, 0.71, 0.05):
            preds = (probs >= cand_thr).astype(np.int64)
            score = float(f1_score(labels, preds, zero_division=0))
            if score > best_f1:
                best_f1 = score
                best_thr = float(round(float(cand_thr), 2))
        f1 = best_f1
        used_thr = best_thr
    else:
        preds = (probs >= threshold).astype(np.int64)
        f1 = float(f1_score(labels, preds, zero_division=0))
        used_thr = float(threshold)

    metrics = {
        "auc": round(auc, 4),
        "ap": round(ap, 4),
        "f1": round(f1, 4),
        "direction_accuracy": round(dir_acc, 4),
        "max_sym_diff": round(max_sym_diff, 4),
    }
    return metrics, used_thr, asymmetry_verified


def train_dataset(dataset_id: str, epochs: int = 200) -> Path:
    """Train all 4 GNN architectures on a dataset and export checkpoints + metrics.json."""
    set_seed(SEED)
    cfg = get_dataset_config(dataset_id)
    artifacts_dir: Path = cfg["artifacts_abs"]
    feat_path = artifacts_dir / "node_features.pt"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"Missing cached embeddings at {feat_path}. Run src/embedder.py first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat_payload = torch.load(feat_path, map_location="cpu", weights_only=False)
    llm_emb: torch.Tensor = feat_payload["llm_embeddings"]
    chap_norm: torch.Tensor = feat_payload["chapter_norm"]
    id_to_idx: dict[str, int] = feat_payload["id_to_idx"]
    has_true_syllabus_order: bool = bool(feat_payload.get("has_true_syllabus_order", True))

    x_cpu = torch.cat([llm_emb, chap_norm], dim=-1).to(torch.float32)
    x = x_cpu.to(device)
    num_nodes, in_dim = x.shape

    all_pos = load_edges_as_indices(cfg["edges_abs"], id_to_idx)
    all_pos_set = set(all_pos)

    rng = random.Random(SEED)
    shuffled = list(all_pos)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)
    train_pos = shuffled[:n_train]
    val_pos = shuffled[n_train : n_train + n_val]
    test_pos = shuffled[n_train + n_val :]

    # Guardrail 1: Message passing ONLY sees train_pos edges.
    train_edge_index = torch.tensor(train_pos, dtype=torch.long, device=device).t().contiguous()

    val_neg = build_negative_edges(val_pos, all_pos_set, num_nodes, random.Random(SEED + 1))
    test_neg = build_negative_edges(test_pos, all_pos_set, num_nodes, random.Random(SEED + 2))

    train_pos_tensor = torch.tensor(train_pos, dtype=torch.long, device=device).t().contiguous()
    criterion = nn.BCEWithLogitsLoss()

    results_models: dict[str, dict[str, object]] = {}

    for m_idx, model_name in enumerate(MODEL_NAMES):
        set_seed(SEED + m_idx * 10)
        model = PrerequisiteGNN(
            in_dim=in_dim,
            hidden_dim=128,
            out_dim=64,
            encoder_type=model_name,
            dropout=0.3,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

        best_val_score = -1.0
        best_state = None
        best_thr = 0.5
        epoch_rng = random.Random(SEED + 100 + m_idx)

        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad()

            train_neg = build_negative_edges(train_pos, all_pos_set, num_nodes, epoch_rng)
            train_neg_tensor = torch.tensor(train_neg, dtype=torch.long, device=device).t().contiguous()
            train_pairs = torch.cat([train_pos_tensor, train_neg_tensor], dim=1)
            train_labels = torch.cat(
                [
                    torch.ones(len(train_pos), dtype=torch.float32, device=device),
                    torch.zeros(len(train_neg), dtype=torch.float32, device=device),
                ]
            )

            z = model.encode(x, train_edge_index)
            logits = model.decode(z, train_pairs)
            loss = criterion(logits, train_labels)
            loss.backward()
            optimizer.step()

            if epoch % 10 == 0 or epoch == epochs:
                val_metrics, cand_thr, _ = evaluate_split(
                    model, x, train_edge_index, val_pos, val_neg, device, threshold=None
                )
                val_score = 0.5 * val_metrics["auc"] + 0.5 * val_metrics["direction_accuracy"]
                if val_score >= best_val_score:
                    best_val_score = val_score
                    best_thr = cand_thr
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        test_metrics, _, asymmetry_ok = evaluate_split(
            model, x, train_edge_index, test_pos, test_neg, device, threshold=best_thr
        )

        ckpt_path = artifacts_dir / f"{model_name.lower()}.pt"
        torch.save(
            {
                "dataset_id": dataset_id,
                "model_name": model_name,
                "state_dict": best_state,
                "model_config": {
                    "in_dim": in_dim,
                    "hidden_dim": 128,
                    "out_dim": 64,
                    "encoder_type": model_name,
                    "dropout": 0.3,
                },
                "best_threshold": best_thr,
                "train_edge_index": train_edge_index.detach().cpu(),
                "has_true_syllabus_order": has_true_syllabus_order,
                "test_metrics": test_metrics,
            },
            ckpt_path,
        )

        results_models[model_name] = {
            **test_metrics,
            "best_threshold": best_thr,
            "asymmetry_verified": asymmetry_ok,
        }
        print(
            f"[{dataset_id}] {model_name:10s} | "
            f"AUC={test_metrics['auc']:.4f} | AP={test_metrics['ap']:.4f} | "
            f"F1={test_metrics['f1']:.4f} | DirAcc={test_metrics['direction_accuracy']:.4f} | "
            f"thr={best_thr:.2f} | asym={asymmetry_ok}"
        )

    metrics_payload = {
        "dataset_id": dataset_id,
        "display_name": cfg["display_name"],
        "seed": SEED,
        "split": {"train": len(train_pos), "val": len(val_pos), "test": len(test_pos)},
        "embedding_model": feat_payload["model_name"],
        "models": results_models,
    }
    metrics_path = artifacts_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved metrics to {metrics_path}")
    return metrics_path


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Train and evaluate 4 GNN models.")
    parser.add_argument(
        "--dataset",
        default="all",
        help="Dataset ID from data/datasets.json or 'all'",
    )
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()

    targets = list_dataset_ids() if args.dataset == "all" else [args.dataset]
    for did in targets:
        train_dataset(did, epochs=args.epochs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

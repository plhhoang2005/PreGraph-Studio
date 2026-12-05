"""Zero-leakage 5-seed training, ablation study, and inductive cold-start evaluation."""

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from config import MODEL_NAMES, SEED, get_dataset_config, list_dataset_ids
from models import MLPBaseline, PrerequisiteGNN

SEEDS = [42, 43, 44, 45, 46]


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
    known_pos_set: set[tuple[int, int]],
    num_nodes: int,
    rng: random.Random,
    allowed_nodes: list[int] | None = None,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Generate balanced 50% reversed hard negatives (B, A) and 50% random negatives (A, C).

    Strictly filters against `known_pos_set` only (e.g., train_pos_set during training)
    so held-out Val/Test labels never leak into training negative sampling.
    """
    rev_edges: list[tuple[int, int]] = []
    rand_edges: list[tuple[int, int]] = []
    used: set[tuple[int, int]] = set()
    half = len(pos_edges) // 2

    indices = list(range(len(pos_edges)))
    rng.shuffle(indices)

    for idx in indices[:half]:
        u, v = pos_edges[idx]
        cand = (v, u)
        if cand not in known_pos_set and cand not in used:
            rev_edges.append(cand)
            used.add(cand)

    node_pool = allowed_nodes if allowed_nodes is not None else list(range(num_nodes))
    while len(rev_edges) + len(rand_edges) < len(pos_edges):
        a = rng.choice(node_pool)
        b = rng.choice(node_pool)
        if a != b and (a, b) not in known_pos_set and (a, b) not in used:
            rand_edges.append((a, b))
            used.add((a, b))

    all_neg = rev_edges + rand_edges
    return all_neg, rev_edges, rand_edges


def evaluate_split(
    model: nn.Module,
    x: torch.Tensor,
    msg_edge_index: torch.Tensor,
    pos_edges: list[tuple[int, int]],
    neg_edges: list[tuple[int, int]],
    rev_neg_edges: list[tuple[int, int]],
    rand_neg_edges: list[tuple[int, int]],
    device: torch.device,
    threshold: float | None = None,
) -> tuple[dict[str, Any], float, bool]:
    """Evaluate AUC, AP, F1, Direction Accuracy, and breakdown by negative type."""
    model.eval()
    with torch.no_grad():
        z = model.encode(x, msg_edge_index)

        all_pairs = pos_edges + neg_edges
        labels = np.array([1] * len(pos_edges) + [0] * len(neg_edges), dtype=np.int64)
        pair_tensor = torch.tensor(all_pairs, dtype=torch.long, device=device).t().contiguous()
        probs = model.predict_proba(z, pair_tensor).cpu().numpy()

        pos_tensor = torch.tensor(pos_edges, dtype=torch.long, device=device).t().contiguous()
        rev_pairs = [(v, u) for u, v in pos_edges]
        rev_tensor = torch.tensor(rev_pairs, dtype=torch.long, device=device).t().contiguous()

        p_fwd = model.predict_proba(z, pos_tensor).cpu().numpy()
        p_rev = model.predict_proba(z, rev_tensor).cpu().numpy()

        # Breakdown AUC on reversed vs random negatives separately
        if rev_neg_edges:
            rev_n_tensor = torch.tensor(rev_neg_edges, dtype=torch.long, device=device).t().contiguous()
            p_neg_rev = model.predict_proba(z, rev_n_tensor).cpu().numpy()
            auc_rev = float(
                roc_auc_score(
                    np.concatenate([np.ones(len(p_fwd)), np.zeros(len(p_neg_rev))]),
                    np.concatenate([p_fwd, p_neg_rev]),
                )
            )
        else:
            auc_rev = 0.0

        if rand_neg_edges:
            rand_n_tensor = torch.tensor(rand_neg_edges, dtype=torch.long, device=device).t().contiguous()
            p_neg_rand = model.predict_proba(z, rand_n_tensor).cpu().numpy()
            auc_rand = float(
                roc_auc_score(
                    np.concatenate([np.ones(len(p_fwd)), np.zeros(len(p_neg_rand))]),
                    np.concatenate([p_fwd, p_neg_rand]),
                )
            )
        else:
            auc_rand = 0.0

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
        "auc_reversed_only": round(auc_rev, 4),
        "auc_random_only": round(auc_rand, 4),
        "max_sym_diff": round(max_sym_diff, 4),
    }
    return metrics, used_thr, asymmetry_verified


def run_single_split(
    model_builder,
    x: torch.Tensor,
    all_pos: list[tuple[int, int]],
    num_nodes: int,
    seed: int,
    device: torch.device,
    epochs: int = 150,
    allowed_nodes: list[int] | None = None,
) -> tuple[dict[str, Any], float, bool, dict[str, torch.Tensor], torch.Tensor]:
    """Train and evaluate one model on a deterministic zero-leakage edge split."""
    set_seed(seed)
    rng = random.Random(seed)
    shuffled = list(all_pos)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)
    train_pos = shuffled[:n_train]
    val_pos = shuffled[n_train : n_train + n_val]
    test_pos = shuffled[n_train + n_val :]

    # Zero-leakage negative pools:
    # Train negatives only know train_pos; Val negatives know train+val; Test uses all_pos.
    train_known_pos = set(train_pos)
    val_known_pos = train_known_pos | set(val_pos)
    all_pos_set = set(all_pos)

    train_edge_index = torch.tensor(train_pos, dtype=torch.long, device=device).t().contiguous()
    train_pos_tensor = train_edge_index

    val_neg, val_rev, val_rand = build_negative_edges(
        val_pos, val_known_pos, num_nodes, random.Random(seed + 1001), allowed_nodes
    )
    test_neg, test_rev, test_rand = build_negative_edges(
        test_pos, all_pos_set, num_nodes, random.Random(seed + 2002), allowed_nodes
    )

    model = model_builder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    best_val_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_thr = 0.5
    epoch_rng = random.Random(seed + 3003)

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        train_neg, _, _ = build_negative_edges(
            train_pos, train_known_pos, num_nodes, epoch_rng, allowed_nodes
        )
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
                model, x, train_edge_index, val_pos, val_neg, val_rev, val_rand, device, threshold=None
            )
            val_score = 0.5 * val_metrics["auc"] + 0.5 * val_metrics["direction_accuracy"]
            if val_score >= best_val_score:
                best_val_score = val_score
                best_thr = cand_thr
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_metrics, _, asym_ok = evaluate_split(
        model, x, train_edge_index, test_pos, test_neg, test_rev, test_rand, device, threshold=best_thr
    )
    return test_metrics, best_thr, asym_ok, best_state, train_edge_index.detach().cpu()


def aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, float]:
    """Compute mean and std across seeds for core metrics."""
    keys = ("auc", "ap", "f1", "direction_accuracy", "auc_reversed_only", "auc_random_only")
    agg: dict[str, float] = {}
    for k in keys:
        vals = [float(r[k]) for r in runs]
        agg[k] = round(float(np.mean(vals)), 4)
        agg[f"{k}_std"] = round(float(np.std(vals)), 4)
    return agg


def run_cold_start_holdout(
    x: torch.Tensor,
    llm_emb: torch.Tensor,
    all_pos: list[tuple[int, int]],
    num_nodes: int,
    device: torch.device,
    epochs: int = 150,
    top_k: int = 3,
    sim_threshold: float = 0.35,
) -> dict[str, Any]:
    """Evaluate genuine inductive cold-start by holding out 15% of nodes completely from training."""
    runs: list[dict[str, Any]] = []
    in_dim = x.shape[1]
    all_pos_set = set(all_pos)

    for seed in SEEDS:
        set_seed(seed)
        rng = random.Random(seed + 5000)
        nodes = list(range(num_nodes))
        rng.shuffle(nodes)
        n_unseen = max(5, int(0.15 * num_nodes))
        unseen_set = set(nodes[:n_unseen])
        seen_list = sorted(nodes[n_unseen:])

        seen_edges = [(u, v) for u, v in all_pos if u not in unseen_set and v not in unseen_set]
        cold_test_pos = [(u, v) for u, v in all_pos if u in unseen_set or v in unseen_set]
        if len(seen_edges) < 20 or len(cold_test_pos) < 5:
            continue

        rng.shuffle(seen_edges)
        n_tr = int(0.85 * len(seen_edges))
        train_pos = seen_edges[:n_tr]
        val_pos = seen_edges[n_tr:]

        train_known = set(train_pos)
        val_known = train_known | set(val_pos)

        train_edge_index = torch.tensor(train_pos, dtype=torch.long, device=device).t().contiguous()
        train_pos_tensor = train_edge_index
        val_neg, val_rev, val_rand = build_negative_edges(
            val_pos, val_known, num_nodes, random.Random(seed + 6001), allowed_nodes=seen_list
        )

        # Cold-start test negatives: 50% reversed cold edges, 50% random pairs involving unseen nodes
        cold_neg_rev: list[tuple[int, int]] = []
        cold_neg_rand: list[tuple[int, int]] = []
        used_cold: set[tuple[int, int]] = set()
        half = len(cold_test_pos) // 2
        for u, v in cold_test_pos[:half]:
            if (v, u) not in all_pos_set and (v, u) not in used_cold:
                cold_neg_rev.append((v, u))
                used_cold.add((v, u))
        unseen_list = sorted(unseen_set)
        while len(cold_neg_rev) + len(cold_neg_rand) < len(cold_test_pos):
            u = rng.choice(unseen_list)
            v = rng.randrange(num_nodes)
            pair = (u, v) if rng.random() < 0.5 else (v, u)
            if pair[0] != pair[1] and pair not in all_pos_set and pair not in used_cold:
                cold_neg_rand.append(pair)
                used_cold.add(pair)
        cold_neg = cold_neg_rev + cold_neg_rand

        model = PrerequisiteGNN(
            in_dim=in_dim, hidden_dim=128, out_dim=64, encoder_type="GATv2", dropout=0.3
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.BCEWithLogitsLoss()

        best_val = -1.0
        best_state = None
        best_thr = 0.5
        ep_rng = random.Random(seed + 7001)

        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad()
            tr_neg, _, _ = build_negative_edges(
                train_pos, train_known, num_nodes, ep_rng, allowed_nodes=seen_list
            )
            tr_neg_t = torch.tensor(tr_neg, dtype=torch.long, device=device).t().contiguous()
            tr_pairs = torch.cat([train_pos_tensor, tr_neg_t], dim=1)
            tr_labels = torch.cat(
                [
                    torch.ones(len(train_pos), dtype=torch.float32, device=device),
                    torch.zeros(len(tr_neg), dtype=torch.float32, device=device),
                ]
            )
            z = model.encode(x, train_edge_index)
            loss = criterion(model.decode(z, tr_pairs), tr_labels)
            loss.backward()
            optimizer.step()

            if epoch % 10 == 0 or epoch == epochs:
                vm, c_thr, _ = evaluate_split(
                    model, x, train_edge_index, val_pos, val_neg, val_rev, val_rand, device
                )
                score = 0.5 * vm["auc"] + 0.5 * vm["direction_accuracy"]
                if score >= best_val:
                    best_val = score
                    best_thr = c_thr
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        # Attach unseen nodes at inference via Top-3 Cosine Bridge to seen nodes ONLY
        seen_tensor = torch.tensor(seen_list, dtype=torch.long)
        seen_embs = llm_emb[seen_tensor]
        bridge_edges: list[tuple[int, int]] = []
        for u_node in unseen_list:
            sims = F.cosine_similarity(llm_emb[u_node].unsqueeze(0), seen_embs, dim=-1)
            vals, idxs = torch.topk(sims, k=min(top_k, len(seen_list)))
            for s_val, pos_idx in zip(vals.tolist(), idxs.tolist()):
                if s_val >= sim_threshold:
                    s_node = seen_list[pos_idx]
                    bridge_edges.append((s_node, u_node))
                    bridge_edges.append((u_node, s_node))

        if bridge_edges:
            b_t = torch.tensor(bridge_edges, dtype=torch.long, device=device).t().contiguous()
            inf_edge_index = torch.cat([train_edge_index, b_t], dim=1)
        else:
            inf_edge_index = train_edge_index

        cold_metrics, _, _ = evaluate_split(
            model,
            x,
            inf_edge_index,
            cold_test_pos,
            cold_neg,
            cold_neg_rev,
            cold_neg_rand,
            device,
            threshold=best_thr,
        )
        cold_metrics["num_unseen_nodes"] = len(unseen_list)
        cold_metrics["num_cold_edges"] = len(cold_test_pos)
        runs.append(cold_metrics)

    summary = aggregate_runs(runs)
    summary["seeds"] = len(runs)
    summary["avg_unseen_nodes"] = round(float(np.mean([r["num_unseen_nodes"] for r in runs])), 1)
    summary["avg_cold_test_edges"] = round(float(np.mean([r["num_cold_edges"] for r in runs])), 1)
    return summary


def train_dataset(dataset_id: str, epochs: int = 150) -> Path:
    """Run 5-seed evaluation for 4 GNN models + Ablation Study + Cold-start node holdout."""
    cfg = get_dataset_config(dataset_id)
    artifacts_dir: Path = cfg["artifacts_abs"]
    feat_path = artifacts_dir / "node_features.pt"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"Missing cached embeddings at {feat_path}. Run src/embedder.py first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat_payload = torch.load(feat_path, map_location="cpu", weights_only=False)
    llm_emb: torch.Tensor = feat_payload["llm_embeddings"].to(torch.float32)
    chap_norm: torch.Tensor = feat_payload["chapter_norm"].to(torch.float32)
    id_to_idx: dict[str, int] = feat_payload["id_to_idx"]
    has_true_syllabus_order: bool = bool(feat_payload.get("has_true_syllabus_order", True))

    x_full = torch.cat([llm_emb, chap_norm], dim=-1).to(device)
    x_llm_only = llm_emb.to(device)
    x_chap_only = chap_norm.to(device)
    num_nodes, in_dim = x_full.shape

    all_pos = load_edges_as_indices(cfg["edges_abs"], id_to_idx)

    # 1. Main 4x4 Benchmark across 5 seeds
    results_models: dict[str, Any] = {}
    for m_idx, model_name in enumerate(MODEL_NAMES):
        seed_runs: list[dict[str, Any]] = []
        rep_state = None
        rep_train_edges = None
        rep_thr = 0.5
        asym_all = True

        for s_idx, seed in enumerate(SEEDS):
            metrics, best_thr, asym_ok, state, tr_edges = run_single_split(
                model_builder=lambda mn=model_name: PrerequisiteGNN(
                    in_dim=in_dim, hidden_dim=128, out_dim=64, encoder_type=mn, dropout=0.3
                ),
                x=x_full,
                all_pos=all_pos,
                num_nodes=num_nodes,
                seed=seed + m_idx * 100,
                device=device,
                epochs=epochs,
            )
            seed_runs.append({**metrics, "seed": seed, "best_threshold": best_thr})
            asym_all = asym_all and asym_ok
            if s_idx == 0:
                rep_state = state
                rep_train_edges = tr_edges
                rep_thr = best_thr

        agg = aggregate_runs(seed_runs)
        ckpt_path = artifacts_dir / f"{model_name.lower()}.pt"
        torch.save(
            {
                "dataset_id": dataset_id,
                "model_name": model_name,
                "state_dict": rep_state,
                "model_config": {
                    "in_dim": in_dim,
                    "hidden_dim": 128,
                    "out_dim": 64,
                    "encoder_type": model_name,
                    "dropout": 0.3,
                },
                "best_threshold": rep_thr,
                "train_edge_index": rep_train_edges,
                "has_true_syllabus_order": has_true_syllabus_order,
                "test_metrics": agg,
            },
            ckpt_path,
        )

        results_models[model_name] = {
            **agg,
            "best_threshold": rep_thr,
            "asymmetry_verified": asym_all,
            "per_seed": seed_runs,
        }
        print(
            f"[{dataset_id}] {model_name:10s} (5 seeds) | "
            f"AUC={agg['auc']:.4f}±{agg['auc_std']:.4f} | "
            f"AP={agg['ap']:.4f}±{agg['ap_std']:.4f} | "
            f"F1={agg['f1']:.4f}±{agg['f1_std']:.4f} | "
            f"DirAcc={agg['direction_accuracy']:.4f}±{agg['direction_accuracy_std']:.4f}"
        )

    n_total = len(all_pos)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)
    n_test = n_total - n_train - n_val

    metrics_payload = {
        "dataset_id": dataset_id,
        "display_name": cfg["display_name"],
        "seeds": SEEDS,
        "protocol": "Zero-Leakage Negative Sampling (Train negs exclude only Train pos; 5-seed Mean ± Std)",
        "split": {"train": n_train, "val": n_val, "test": n_test},
        "embedding_model": feat_payload["model_name"],
        "models": results_models,
    }
    metrics_path = artifacts_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 2. Ablation Study across the same 5 seeds
    ablation_configs: list[tuple[str, torch.Tensor, Any]] = []
    if has_true_syllabus_order:
        ablation_configs.append(
            (
                "1. Chapter-Only (MLP, no LLM/GNN)",
                x_chap_only,
                lambda: MLPBaseline(in_dim=1, hidden_dim=32, out_dim=16, dropout=0.1),
            )
        )
    ablation_configs.append(
        (
            "2. LLM-Only (MLP, no GNN/Chapter)",
            x_llm_only,
            lambda: MLPBaseline(in_dim=x_llm_only.shape[1], hidden_dim=128, out_dim=64, dropout=0.3),
        )
    )
    if has_true_syllabus_order:
        ablation_configs.append(
            (
                "3. LLM + Chapter (MLP, no GNN)",
                x_full,
                lambda: MLPBaseline(in_dim=in_dim, hidden_dim=128, out_dim=64, dropout=0.3),
            )
        )
        ablation_configs.append(
            (
                "4. LLM + GATv2 (No Chapter)",
                x_llm_only,
                lambda: PrerequisiteGNN(
                    in_dim=x_llm_only.shape[1], hidden_dim=128, out_dim=64, encoder_type="GATv2", dropout=0.3
                ),
            )
        )
    ablation_configs.append(
        (
            "5. Full PreGraph (LLM + GATv2)" if not has_true_syllabus_order else "5. Full PreGraph (LLM + Chapter + GATv2)",
            x_full,
            lambda: PrerequisiteGNN(
                in_dim=in_dim, hidden_dim=128, out_dim=64, encoder_type="GATv2", dropout=0.3
            ),
        )
    )

    ablation_rows: list[dict[str, Any]] = []
    for variant_name, x_var, builder in ablation_configs:
        var_runs: list[dict[str, Any]] = []
        for seed in SEEDS:
            m, _, _, _, _ = run_single_split(
                model_builder=builder,
                x=x_var,
                all_pos=all_pos,
                num_nodes=num_nodes,
                seed=seed + 200,
                device=device,
                epochs=epochs,
            )
            var_runs.append(m)
        var_agg = aggregate_runs(var_runs)
        ablation_rows.append({"variant": variant_name, **var_agg})
        print(
            f"[{dataset_id}] Ablation | {variant_name:40s} | "
            f"AUC={var_agg['auc']:.4f}±{var_agg['auc_std']:.4f} | "
            f"DirAcc={var_agg['direction_accuracy']:.4f}±{var_agg['direction_accuracy_std']:.4f}"
        )

    # 3. Inductive Cold-Start Holdout (15% nodes completely unseen during training)
    cold_start_summary = run_cold_start_holdout(
        x=x_full,
        llm_emb=llm_emb,
        all_pos=all_pos,
        num_nodes=num_nodes,
        device=device,
        epochs=epochs,
    )
    print(
        f"[{dataset_id}] Cold-Start (15% Unseen Nodes, 5 seeds) | "
        f"AUC={cold_start_summary['auc']:.4f}±{cold_start_summary['auc_std']:.4f} | "
        f"DirAcc={cold_start_summary['direction_accuracy']:.4f}±{cold_start_summary['direction_accuracy_std']:.4f}"
    )

    ablation_payload = {
        "dataset_id": dataset_id,
        "seeds": SEEDS,
        "ablation": ablation_rows,
        "cold_start_node_holdout": cold_start_summary,
    }
    ablation_path = artifacts_dir / "ablation.json"
    ablation_path.write_text(
        json.dumps(ablation_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved metrics & ablation to {artifacts_dir}")
    return metrics_path


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Train 5-seed GNN models, ablation, and cold-start eval.")
    parser.add_argument(
        "--dataset",
        default="all",
        help="Dataset ID from data/datasets.json or 'all'",
    )
    parser.add_argument("--epochs", type=int, default=150)
    args = parser.parse_args()

    targets = list_dataset_ids() if args.dataset == "all" else [args.dataset]
    for did in targets:
        train_dataset(did, epochs=args.epochs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Extract and cache multilingual LLM node embeddings for PreGraph Studio."""

import argparse
import csv
import sys
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL_NAME, get_dataset_config, list_dataset_ids

_MODEL_CACHE: dict[str, SentenceTransformer] = {}


def get_embedder(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load and cache the local SentenceTransformer model."""
    if model_name not in _MODEL_CACHE:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name, device=device)
    return _MODEL_CACHE[model_name]


def format_node_text(row: dict[str, str], include_chapter_in_text: bool = True) -> str:
    """Format node name, description, syllabus excerpt, and optional chapter order into text."""
    name = row["name"].strip()
    desc = row["description"].strip()
    syl = row["syllabus_text"].strip()
    lang = row.get("lang", "vi").strip().lower()
    chapter = row.get("chapter_order", "1").strip()

    if lang == "vi":
        base = f"Khái niệm: {name}. Mô tả: {desc}. Giáo trình: {syl}"
        if include_chapter_in_text:
            base += f" (Thứ tự chương: {chapter})."
        return base

    base = f"Concept: {name}. Description: {desc}. Syllabus: {syl}"
    if include_chapter_in_text:
        base += f" (Module order: {chapter})."
    return base


def encode_texts(texts: list[str], model_name: str = EMBEDDING_MODEL_NAME) -> torch.Tensor:
    """Encode a list of texts into L2-normalized float32 embeddings on CPU."""
    model = get_embedder(model_name)
    vecs = model.encode(
        texts,
        batch_size=32,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vecs.detach().cpu().to(torch.float32)


def extract_embeddings(dataset_id: str, model_name: str = EMBEDDING_MODEL_NAME) -> Path:
    """Extract LLM node features and save cached artifacts/<dataset_id>/node_features.pt."""
    cfg = get_dataset_config(dataset_id)
    nodes_path: Path = cfg["nodes_abs"]
    artifacts_dir: Path = cfg["artifacts_abs"]
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # For benchmark_en, chapter_order reflects topological layering from edges,
    # so exclude it from features to prevent topological leakage.
    has_true_syllabus_order = dataset_id != "benchmark_en"

    rows: list[dict[str, str]] = []
    with nodes_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    node_ids = [r["node_id"].strip() for r in rows]
    id_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}
    texts = [format_node_text(r, include_chapter_in_text=has_true_syllabus_order) for r in rows]
    llm_embeddings = encode_texts(texts, model_name=model_name)

    if has_true_syllabus_order:
        raw_chaps = [float(r["chapter_order"]) for r in rows]
        max_chap = max(raw_chaps) if raw_chaps else 1.0
        chapter_norm = torch.tensor(
            [[c / max(max_chap, 1.0)] for c in raw_chaps], dtype=torch.float32
        )
    else:
        chapter_norm = torch.zeros((len(rows), 1), dtype=torch.float32)

    out_path = artifacts_dir / "node_features.pt"
    payload = {
        "dataset_id": dataset_id,
        "model_name": model_name,
        "node_ids": node_ids,
        "id_to_idx": id_to_idx,
        "llm_embeddings": llm_embeddings,
        "chapter_norm": chapter_norm,
        "has_true_syllabus_order": has_true_syllabus_order,
    }
    torch.save(payload, out_path)
    print(
        f"[Embedder] Saved {out_path} | nodes={len(node_ids)} | "
        f"llm_dim={llm_embeddings.shape[1]} | syllabus_order={has_true_syllabus_order}"
    )
    return out_path


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Extract and cache LLM embeddings.")
    parser.add_argument(
        "--dataset",
        default="all",
        help="Dataset ID from data/datasets.json or 'all'",
    )
    args = parser.parse_args()

    targets = list_dataset_ids() if args.dataset == "all" else [args.dataset]
    for did in targets:
        extract_embeddings(did)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Inference engine for pairwise prerequisite direction, cold-start concepts, and semi-automatic maps."""

import csv
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd
import torch
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import EMBEDDING_MODEL_NAME, get_dataset_config
from embedder import encode_texts, format_node_text
from models import PrerequisiteGNN

REQUIRED_NODE_COLS = (
    "node_id",
    "name",
    "description",
    "syllabus_text",
    "chapter_order",
    "domain",
    "lang",
)


class PrerequisitePredictor:
    """Predictor supporting existing concepts, cold-start concepts, and full map suggestions."""

    def __init__(
        self,
        dataset_id: str,
        model_name: str = "GATv2",
        custom_nodes_df: pd.DataFrame | None = None,
        custom_edges_df: pd.DataFrame | None = None,
        custom_label: str | None = None,
    ) -> None:
        self.dataset_id = dataset_id
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        cfg = get_dataset_config(dataset_id)
        self.artifacts_dir: Path = cfg["artifacts_abs"]
        self.display_name = custom_label or cfg["display_name"]
        self.lang = cfg["lang"]

        ckpt_path = self.artifacts_dir / f"{model_name.lower()}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model_cfg = ckpt["model_config"]
        self.best_threshold = float(ckpt.get("best_threshold", 0.50))
        self.has_true_syllabus_order = bool(ckpt.get("has_true_syllabus_order", True))

        self.model = PrerequisiteGNN(**model_cfg).to(self.device)
        self.model.load_state_dict({k: v.to(self.device) for k, v in ckpt["state_dict"].items()})
        self.model.eval()

        metrics_path = self.artifacts_dir / "metrics.json"
        self.metrics_data: dict[str, Any] = (
            json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics_path.exists()
            else {}
        )

        if custom_nodes_df is not None:
            self._init_from_custom_data(custom_nodes_df, custom_edges_df)
        else:
            self._init_from_preset(cfg, ckpt)

    def _init_from_preset(self, cfg: dict[str, Any], ckpt: dict[str, Any]) -> None:
        self.nodes_df = pd.read_csv(cfg["nodes_abs"], encoding="utf-8-sig")
        self.edges_df = pd.read_csv(cfg["edges_abs"], encoding="utf-8-sig")

        feat_payload = torch.load(
            self.artifacts_dir / "node_features.pt", map_location="cpu", weights_only=False
        )
        self.node_ids: list[str] = list(feat_payload["node_ids"])
        self.id_to_idx: dict[str, int] = dict(feat_payload["id_to_idx"])
        self.llm_embeddings: torch.Tensor = feat_payload["llm_embeddings"].to(torch.float32)
        self.chapter_norm: torch.Tensor = feat_payload["chapter_norm"].to(torch.float32)
        self.max_chapter = float(self.nodes_df["chapter_order"].astype(float).max()) if len(self.nodes_df) else 1.0

        self.x_base = torch.cat([self.llm_embeddings, self.chapter_norm], dim=-1).to(self.device)
        self.train_edge_index = ckpt["train_edge_index"].to(self.device)

        with torch.no_grad():
            self.z_base = self.model.encode(self.x_base, self.train_edge_index)

        self.nodes_by_id = {
            str(row["node_id"]).strip(): row.to_dict()
            for _, row in self.nodes_df.iterrows()
        }

    def _init_from_custom_data(
        self, nodes_df: pd.DataFrame, edges_df: pd.DataFrame | None
    ) -> None:
        self.nodes_df = nodes_df.copy()
        self.edges_df = (
            edges_df.copy()
            if edges_df is not None
            else pd.DataFrame(columns=["source_id", "target_id"])
        )
        self.node_ids = [str(x).strip() for x in self.nodes_df["node_id"].tolist()]
        self.id_to_idx = {nid: idx for idx, nid in enumerate(self.node_ids)}
        self.lang = str(self.nodes_df["lang"].iloc[0]).strip().lower() if len(self.nodes_df) else "vi"

        rows = self.nodes_df.to_dict(orient="records")
        texts = [
            format_node_text(
                {k: str(v) for k, v in r.items()},
                include_chapter_in_text=self.has_true_syllabus_order,
            )
            for r in rows
        ]
        self.llm_embeddings = encode_texts(texts, model_name=EMBEDDING_MODEL_NAME)

        raw_chaps = [float(r["chapter_order"]) for r in rows]
        self.max_chapter = max(raw_chaps) if raw_chaps else 1.0
        if self.has_true_syllabus_order:
            self.chapter_norm = torch.tensor(
                [[c / max(self.max_chapter, 1.0)] for c in raw_chaps], dtype=torch.float32
            )
        else:
            self.chapter_norm = torch.zeros((len(rows), 1), dtype=torch.float32)

        self.x_base = torch.cat([self.llm_embeddings, self.chapter_norm], dim=-1).to(self.device)

        edge_pairs: list[tuple[int, int]] = []
        for _, row in self.edges_df.iterrows():
            src = str(row["source_id"]).strip()
            dst = str(row["target_id"]).strip()
            if src in self.id_to_idx and dst in self.id_to_idx and src != dst:
                edge_pairs.append((self.id_to_idx[src], self.id_to_idx[dst]))

        if edge_pairs:
            self.train_edge_index = torch.tensor(edge_pairs, dtype=torch.long, device=self.device).t().contiguous()
        else:
            self.train_edge_index = torch.empty((2, 0), dtype=torch.long, device=self.device)

        with torch.no_grad():
            self.z_base = self.model.encode(self.x_base, self.train_edge_index)

        self.nodes_by_id = {
            str(row["node_id"]).strip(): row.to_dict()
            for _, row in self.nodes_df.iterrows()
        }

    def _encode_unseen_feature(self, concept: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a cold-start concept dict into (llm_vec[384], full_feat[385])."""
        row = {
            "name": str(concept.get("name", "")).strip(),
            "description": str(concept.get("description", "")).strip() or str(concept.get("name", "")).strip(),
            "syllabus_text": str(concept.get("syllabus_text", "")).strip() or "Khái niệm bổ sung mới.",
            "chapter_order": str(concept.get("chapter_order", 1)),
            "lang": str(concept.get("lang", self.lang)),
        }
        text = format_node_text(row, include_chapter_in_text=self.has_true_syllabus_order)
        llm_vec = encode_texts([text], model_name=EMBEDDING_MODEL_NAME)[0]
        if self.has_true_syllabus_order:
            chap_val = float(row["chapter_order"]) / max(self.max_chapter, 1.0)
        else:
            chap_val = 0.0
        chap_tensor = torch.tensor([chap_val], dtype=torch.float32)
        full_feat = torch.cat([llm_vec, chap_tensor], dim=-1)
        return llm_vec, full_feat

    def _resolve_concepts_with_cold_start(
        self, concepts: list[str | dict[str, Any]], top_k: int = 3, sim_threshold: float = 0.35
    ) -> tuple[torch.Tensor, list[int], list[dict[str, Any]], list[list[dict[str, Any]]]]:
        """Resolve a batch of existing node IDs and unseen dicts into latent z embeddings."""
        extra_feats: list[torch.Tensor] = []
        extra_edges: list[tuple[int, int]] = []
        resolved_indices: list[int] = []
        meta_list: list[dict[str, Any]] = []
        bridges_per_item: list[list[dict[str, Any]]] = []

        base_count = self.x_base.shape[0]
        next_idx = base_count

        for item in concepts:
            if isinstance(item, str) and item in self.id_to_idx:
                idx = self.id_to_idx[item]
                resolved_indices.append(idx)
                row = self.nodes_by_id[item]
                meta_list.append(
                    {
                        "id": item,
                        "name": str(row["name"]),
                        "is_cold_start": False,
                    }
                )
                bridges_per_item.append([])
            else:
                cdict = item if isinstance(item, dict) else {"name": str(item)}
                llm_vec, full_feat = self._encode_unseen_feature(cdict)
                extra_feats.append(full_feat)

                bridge_info: list[dict[str, Any]] = []
                if base_count > 0:
                    sims = F.cosine_similarity(
                        llm_vec.unsqueeze(0), self.llm_embeddings, dim=-1
                    )
                    k_eff = min(top_k, base_count)
                    vals, idxs = torch.topk(sims, k=k_eff)
                    for sim_val, n_idx in zip(vals.tolist(), idxs.tolist()):
                        if sim_val >= sim_threshold:
                            # Bidirectional bridge lets the unseen node exchange context during encoding.
                            extra_edges.append((n_idx, next_idx))
                            extra_edges.append((next_idx, n_idx))
                            nid = self.node_ids[n_idx]
                            bridge_info.append(
                                {
                                    "node_id": nid,
                                    "name": str(self.nodes_by_id[nid]["name"]),
                                    "similarity": round(float(sim_val), 4),
                                }
                            )

                resolved_indices.append(next_idx)
                meta_list.append(
                    {
                        "id": str(cdict.get("node_id") or f"NEW_{next_idx}"),
                        "name": str(cdict.get("name", f"Concept {next_idx}")),
                        "is_cold_start": True,
                    }
                )
                bridges_per_item.append(bridge_info)
                next_idx += 1

        if not extra_feats:
            return self.z_base, resolved_indices, meta_list, bridges_per_item

        x_ext = torch.cat(
            [self.x_base, torch.stack(extra_feats, dim=0).to(self.device)], dim=0
        )
        if extra_edges:
            ext_edge_tensor = torch.tensor(extra_edges, dtype=torch.long, device=self.device).t().contiguous()
            edge_index_ext = torch.cat([self.train_edge_index, ext_edge_tensor], dim=1)
        else:
            edge_index_ext = self.train_edge_index

        with torch.no_grad():
            z_ext = self.model.encode(x_ext, edge_index_ext)

        return z_ext, resolved_indices, meta_list, bridges_per_item

    def predict_pair(
        self,
        concept_a: str | dict[str, Any],
        concept_b: str | dict[str, Any],
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Predict directed prerequisite probabilities P(A->B) and P(B->A)."""
        thr = self.best_threshold if threshold is None else float(threshold)
        z_all, indices, meta, bridges = self._resolve_concepts_with_cold_start([concept_a, concept_b])
        idx_a, idx_b = indices[0], indices[1]

        pairs = torch.tensor([[idx_a, idx_b], [idx_b, idx_a]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            probs = self.model.predict_proba(z_all, pairs).cpu().tolist()

        p_ab = float(probs[0])
        p_ba = float(probs[1])
        name_a = meta[0]["name"]
        name_b = meta[1]["name"]

        if p_ab >= thr and p_ab > p_ba:
            relation = "A_TO_B"
            conclusion = f'"{name_a}" là kiến thức tiên quyết của "{name_b}"'
        elif p_ba >= thr and p_ba > p_ab:
            relation = "B_TO_A"
            conclusion = f'"{name_b}" là kiến thức tiên quyết của "{name_a}"'
        else:
            relation = "INDEPENDENT"
            conclusion = "Hai khái niệm không có quan hệ tiên quyết trực tiếp"

        ground_truth = "unknown"
        if not meta[0]["is_cold_start"] and not meta[1]["is_cold_start"]:
            id_a, id_b = meta[0]["id"], meta[1]["id"]
            edge_set = {
                (str(r["source_id"]).strip(), str(r["target_id"]).strip())
                for _, r in self.edges_df.iterrows()
            }
            if (id_a, id_b) in edge_set:
                ground_truth = "A_TO_B"
            elif (id_b, id_a) in edge_set:
                ground_truth = "B_TO_A"
            else:
                ground_truth = "NO_DIRECT_EDGE"

        return {
            "concept_a": meta[0],
            "concept_b": meta[1],
            "p_ab": round(p_ab, 4),
            "p_ba": round(p_ba, 4),
            "asymmetry_gap": round(abs(p_ab - p_ba), 4),
            "threshold": thr,
            "relation": relation,
            "conclusion": conclusion,
            "ground_truth": ground_truth,
            "bridges_a": bridges[0],
            "bridges_b": bridges[1],
        }

    def suggest_concept_map(
        self,
        concepts: list[str | dict[str, Any]],
        threshold: float = 0.65,
        max_edges: int = 40,
    ) -> list[dict[str, Any]]:
        """Suggest directed prerequisite edges among selected or newly entered concepts."""
        if len(concepts) < 2:
            return []

        z_all, indices, meta, _ = self._resolve_concepts_with_cold_start(concepts)
        pair_src: list[int] = []
        pair_dst: list[int] = []
        pair_meta: list[tuple[int, int]] = []

        n = len(concepts)
        for i in range(n):
            for j in range(i + 1, n):
                pair_src.extend([indices[i], indices[j]])
                pair_dst.extend([indices[j], indices[i]])
                pair_meta.append((i, j))

        pair_tensor = torch.tensor([pair_src, pair_dst], dtype=torch.long, device=self.device)
        with torch.no_grad():
            probs = self.model.predict_proba(z_all, pair_tensor).cpu().tolist()

        suggestions: list[dict[str, Any]] = []
        for k, (i, j) in enumerate(pair_meta):
            p_ij = float(probs[2 * k])
            p_ji = float(probs[2 * k + 1])
            if max(p_ij, p_ji) < threshold:
                continue
            if p_ij >= p_ji:
                s_idx, t_idx, conf = i, j, p_ij
            else:
                s_idx, t_idx, conf = j, i, p_ji

            suggestions.append(
                {
                    "source_id": meta[s_idx]["id"],
                    "source_name": meta[s_idx]["name"],
                    "target_id": meta[t_idx]["id"],
                    "target_name": meta[t_idx]["name"],
                    "confidence": round(conf, 4),
                    "status": "suggested",
                }
            )

        suggestions.sort(key=lambda e: -e["confidence"])
        return suggestions[:max_edges]

    @staticmethod
    def check_dag(node_ids: list[str], edges: list[dict[str, Any]]) -> dict[str, Any]:
        """Validate whether current concept map edges form a strict DAG."""
        g = nx.DiGraph()
        for nid in node_ids:
            g.add_node(nid)
        for edge in edges:
            src = str(edge["source_id"])
            dst = str(edge["target_id"])
            if src != dst:
                g.add_edge(src, dst)

        is_dag = nx.is_directed_acyclic_graph(g)
        if is_dag:
            return {
                "is_dag": True,
                "cycle": [],
                "topological_order": list(nx.topological_sort(g)),
            }

        try:
            cyc_edges = nx.find_cycle(g, orientation="original")
            cycle_nodes = [e[0] for e in cyc_edges] + [cyc_edges[-1][1]]
        except nx.NetworkXNoCycle:
            cycle_nodes = []

        return {
            "is_dag": False,
            "cycle": cycle_nodes,
            "topological_order": [],
        }

    @staticmethod
    def extract_concepts_from_syllabus(raw_text: str, lang: str = "vi") -> list[dict[str, Any]]:
        """Parse pasted syllabus outline lines into concept dictionaries."""
        lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
        concepts: list[dict[str, Any]] = []
        seen_names: set[str] = set()

        for idx, line in enumerate(lines, start=1):
            cleaned = re.sub(r"^(?:[-*•]+|\d+[.)]|Chương\s*\d+[:.\-]?|Chapter\s*\d+[:.\-]?)\s*", "", line, flags=re.IGNORECASE).strip()
            if not cleaned:
                continue

            if ":" in cleaned:
                name_part, desc_part = cleaned.split(":", 1)
            elif " - " in cleaned:
                name_part, desc_part = cleaned.split(" - ", 1)
            else:
                name_part, desc_part = cleaned, f"Khái niệm trích xuất từ đề cương: {cleaned}."

            name = name_part.strip()
            if not name or name.lower() in seen_names:
                continue
            seen_names.add(name.lower())

            concepts.append(
                {
                    "node_id": f"SYL_{len(concepts) + 1:02d}",
                    "name": name,
                    "description": desc_part.strip() or name,
                    "syllabus_text": cleaned,
                    "chapter_order": len(concepts) + 1,
                    "domain": "custom_syllabus",
                    "lang": lang,
                }
            )
        return concepts

    @staticmethod
    def validate_uploaded_tables(
        nodes_df: pd.DataFrame, edges_df: pd.DataFrame | None = None
    ) -> list[str]:
        """Validate uploaded custom organization CSV tables."""
        errors: list[str] = []
        missing = [c for c in REQUIRED_NODE_COLS if c not in nodes_df.columns]
        if missing:
            errors.append(f"File nodes.csv thiếu cột bắt buộc: {missing}")
            return errors
        if len(nodes_df) < 2:
            errors.append("File nodes.csv cần tối thiểu 2 khái niệm.")
            return errors
        if nodes_df["node_id"].astype(str).duplicated().any():
            errors.append("File nodes.csv có node_id bị trùng lặp.")

        valid_ids = set(nodes_df["node_id"].astype(str).str.strip())
        if edges_df is not None and len(edges_df) > 0:
            if not {"source_id", "target_id"}.issubset(edges_df.columns):
                errors.append("File edges.csv thiếu cột source_id hoặc target_id.")
                return errors
            edge_dicts = []
            for _, row in edges_df.iterrows():
                s = str(row["source_id"]).strip()
                t = str(row["target_id"]).strip()
                if s not in valid_ids or t not in valid_ids:
                    errors.append(f"Cạnh ({s} -> {t}) chứa node_id không có trong nodes.csv.")
                    break
                edge_dicts.append({"source_id": s, "target_id": t})
            if not errors:
                dag_res = PrerequisitePredictor.check_dag(list(valid_ids), edge_dicts)
                if not dag_res["is_dag"]:
                    errors.append(f"Đồ thị tải lên có chu trình vi phạm DAG: {' -> '.join(dag_res['cycle'])}")
        return errors

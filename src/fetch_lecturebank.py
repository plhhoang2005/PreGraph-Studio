"""Fetch and clean the Yale LectureBank prerequisite dataset into a strict DAG."""

import csv
import io
import json
import re
import urllib.request
from collections import defaultdict, deque
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/Yale-LILY/LectureBank/master"
ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "data" / "benchmark_en"

STOPWORDS = {
    "and", "or", "the", "of", "in", "for", "to", "a", "an", "with",
    "on", "by", "from", "using", "based", "models", "model", "introduction",
}


def fetch_text(rel_path: str) -> str:
    url = f"{BASE_URL}/{rel_path}"
    with urllib.request.urlopen(url, timeout=20) as resp:
        return resp.read().decode("utf-8", errors="replace")


def tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    return {t for t in tokens if len(t) > 2 and t not in STOPWORDS}


def find_cycle(nodes: list[str], adj: dict[str, list[str]]) -> list[str] | None:
    """Return node list forming a directed cycle if one exists, else None."""
    state: dict[str, int] = {}
    parent: dict[str, str] = {}

    def dfs(u: str) -> list[str] | None:
        state[u] = 1
        for v in adj.get(u, []):
            v_state = state.get(v, 0)
            if v_state == 0:
                parent[v] = u
                cyc = dfs(v)
                if cyc is not None:
                    return cyc
            elif v_state == 1:
                path = [v]
                cur = u
                while cur != v and cur in parent:
                    path.append(cur)
                    cur = parent[cur]
                path.append(v)
                path.reverse()
                return path
        state[u] = 2
        return None

    for nid in nodes:
        if state.get(nid, 0) == 0:
            cyc = dfs(nid)
            if cyc is not None:
                return cyc
    return None


def clean_to_dag(
    node_ids: list[str], raw_edges: set[tuple[str, str]]
) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """Resolve symmetric edges and cycles deterministically using foundation_score."""
    out_deg: dict[str, int] = defaultdict(int)
    in_deg: dict[str, int] = defaultdict(int)
    for u, v in raw_edges:
        out_deg[u] += 1
        in_deg[v] += 1

    foundation = {nid: out_deg[nid] - in_deg[nid] for nid in node_ids}

    # Step 1: Resolve symmetric pairs (u, v) and (v, u)
    kept: set[tuple[str, str]] = set()
    symmetric_removed = 0
    for u, v in sorted(raw_edges, key=lambda e: (int(e[0]), int(e[1]))):
        if (v, u) in raw_edges:
            if u < v:
                score_uv = foundation[u] - foundation[v]
                score_vu = foundation[v] - foundation[u]
                if score_uv > score_vu or (score_uv == score_vu and int(u) < int(v)):
                    kept.add((u, v))
                else:
                    kept.add((v, u))
                symmetric_removed += 1
        else:
            kept.add((u, v))

    # Step 2: Iteratively break remaining cycles >= 3
    cycle_edges_removed = 0
    ordered_nodes = sorted(node_ids, key=lambda x: int(x))
    while True:
        adj: dict[str, list[str]] = defaultdict(list)
        for u, v in sorted(kept, key=lambda e: (int(e[0]), int(e[1]))):
            adj[u].append(v)
        cyc = find_cycle(ordered_nodes, adj)
        if cyc is None:
            break
        cycle_pairs = [(cyc[i], cyc[i + 1]) for i in range(len(cyc) - 1)]
        # Cut the weakest forward edge (lowest foundation[u] - foundation[v])
        worst_edge = min(
            cycle_pairs,
            key=lambda e: (foundation[e[0]] - foundation[e[1]], -int(e[0]), -int(e[1])),
        )
        kept.remove(worst_edge)
        cycle_edges_removed += 1

    final_edges = sorted(kept, key=lambda e: (int(e[0]), int(e[1])))
    stats = {
        "raw_positive_edges": len(raw_edges),
        "symmetric_edges_removed": symmetric_removed,
        "cycle_edges_removed": cycle_edges_removed,
        "final_dag_edges": len(final_edges),
    }
    return final_edges, stats


def compute_topological_chapters(
    node_ids: list[str], edges: list[tuple[str, str]]
) -> dict[str, int]:
    """Assign chapter_order >= 1 via longest-path topological layering."""
    adj: dict[str, list[str]] = defaultdict(list)
    indeg: dict[str, int] = {nid: 0 for nid in node_ids}
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1

    layer = {nid: 1 for nid in node_ids}
    q = deque(sorted([nid for nid in node_ids if indeg[nid] == 0], key=int))
    while q:
        u = q.popleft()
        for v in adj[u]:
            if layer[u] + 1 > layer[v]:
                layer[v] = layer[u] + 1
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return layer


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    topics_text = fetch_text("LB-Paper/208topics.csv")
    prereq_text = fetch_text("LB-Paper/prerequisite_annotation.csv")
    tax_text = fetch_text("LB-Paper/taxonomy.tsv")
    lb_text = fetch_text("LB-Paper/lecturebank.tsv")
    alldata_text = fetch_text("alldata.tsv")

    topics: dict[str, tuple[str, str]] = {}
    for row in csv.reader(io.StringIO(topics_text)):
        if len(row) >= 2 and row[0].strip():
            tid = row[0].strip()
            name = row[1].strip()
            wiki = row[2].strip() if len(row) > 2 else "NULL"
            topics[tid] = (name, wiki)

    # Map taxonomy names -> true_id and parent_topic
    tax_name_to_true: dict[str, str] = {}
    tax_id_to_name: dict[str, str] = {}
    tax_name_to_parent: dict[str, str] = {}
    for row in csv.reader(io.StringIO(tax_text), delimiter="\t"):
        if len(row) >= 4 and row[0].strip() != "id":
            tid, tname, parent_id, true_id = (c.strip() for c in row[:4])
            tax_id_to_name[tid] = tname
            tax_name_to_true[tname.lower()] = true_id
            tax_name_to_parent[tname.lower()] = parent_id

    # Collect lecture slides grouped by true_id and full list for keyword fallback
    lectures_by_true: dict[str, list[str]] = defaultdict(list)
    all_lectures: list[tuple[set[str], str]] = []
    for row in csv.reader(io.StringIO(lb_text), delimiter="\t"):
        if len(row) >= 8:
            title, true_id, year, instructor, venue = (
                row[1].strip(),
                row[3].strip(),
                row[4].strip(),
                row[5].strip(),
                row[7].strip(),
            )
            entry = f"{title} ({venue} {year}, {instructor})"
            lectures_by_true[true_id].append(entry)
            toks = tokenize(title)
            if toks:
                all_lectures.append((toks, entry))

    # Enrich keyword fallback pool with alldata.tsv
    seen_entries = {e for _, e in all_lectures}
    for row in csv.reader(io.StringIO(alldata_text), delimiter="\t"):
        if len(row) >= 7 and row[0].strip() != "ID":
            instructor, title, venue, year = (
                row[1].strip(),
                row[2].strip(),
                row[5].strip(),
                row[6].strip(),
            )
            entry = f"{title} ({venue} {year}, {instructor})"
            if entry not in seen_entries:
                toks = tokenize(title)
                if toks:
                    all_lectures.append((toks, entry))
                    seen_entries.add(entry)

    # Parse raw positive edges
    raw_edges: set[tuple[str, str]] = set()
    for row in csv.reader(io.StringIO(prereq_text)):
        if len(row) >= 3 and row[2].strip() == "1":
            u, v = row[0].strip(), row[1].strip()
            if u in topics and v in topics and u != v:
                raw_edges.add((u, v))

    node_ids = sorted(topics.keys(), key=int)
    clean_edges, clean_stats = clean_to_dag(node_ids, raw_edges)
    chapters = compute_topological_chapters(node_ids, clean_edges)

    nodes_path = OUT_DIR / "nodes.csv"
    edges_path = OUT_DIR / "edges.csv"

    with nodes_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["node_id", "name", "description", "syllabus_text", "chapter_order", "domain", "lang"])
        for tid in node_ids:
            name, wiki = topics[tid]
            lower_name = name.lower()
            parent_name = tax_id_to_name.get(tax_name_to_parent.get(lower_name, ""), "NLP and Machine Learning")
            wiki_hint = (
                f"Wikipedia reference: {wiki.split('/wiki/')[-1].replace('_', ' ')}."
                if wiki and wiki != "NULL" and "/wiki/" in wiki
                else "Core academic concept in Computer Science and NLP."
            )
            description = f"{name} is a key concept under {parent_name}. {wiki_hint}"

            matched_slides: list[str] = []
            true_id = tax_name_to_true.get(lower_name)
            if true_id and true_id in lectures_by_true:
                matched_slides = lectures_by_true[true_id][:3]
            else:
                q_toks = tokenize(name)
                if q_toks:
                    scored = [
                        (len(q_toks & l_toks) / max(len(q_toks), 1), entry)
                        for l_toks, entry in all_lectures
                        if q_toks & l_toks
                    ]
                    scored.sort(key=lambda x: (-x[0], x[1]))
                    matched_slides = [entry for _, entry in scored[:3]]

            if matched_slides:
                syllabus_text = "LectureBank University Lectures: " + "; ".join(matched_slides) + "."
            else:
                syllabus_text = f"LectureBank University NLP/AI Curriculum: Module covering {name} in {parent_name}."

            writer.writerow([f"LB_{tid}", name, description, syllabus_text, chapters[tid], "nlp_ai", "en"])

    with edges_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_id", "target_id"])
        for u, v in clean_edges:
            writer.writerow([f"LB_{u}", f"LB_{v}"])

    cut_total = clean_stats["symmetric_edges_removed"] + clean_stats["cycle_edges_removed"]
    cut_ratio = cut_total / max(clean_stats["raw_positive_edges"], 1)
    summary = {
        "dataset_id": "benchmark_en",
        "source": "Yale-LILY/LectureBank",
        "num_nodes": len(node_ids),
        **clean_stats,
        "cut_ratio": round(cut_ratio, 4),
        "max_chapter_order": max(chapters.values(), default=1),
        "lang": "en",
    }
    (OUT_DIR / "dataset_stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Generated {nodes_path} and {edges_path}.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

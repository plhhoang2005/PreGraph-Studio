"""Validate concept nodes and prerequisite edges CSV files as a strict DAG."""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

REQUIRED_NODE_COLS = (
    "node_id",
    "name",
    "description",
    "syllabus_text",
    "chapter_order",
    "domain",
    "lang",
)
REQUIRED_EDGE_COLS = ("source_id", "target_id")


def load_nodes(nodes_path: Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Load and validate node rows from CSV."""
    errors: list[str] = []
    nodes: dict[str, dict[str, str]] = {}

    if not nodes_path.exists():
        return nodes, [f"Khong tim thay file nodes: {nodes_path}"]

    with nodes_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return nodes, [f"File nodes rong: {nodes_path}"]

        missing = [c for c in REQUIRED_NODE_COLS if c not in reader.fieldnames]
        if missing:
            return nodes, [f"Thieu cot bat buoc trong nodes.csv: {missing}"]

        for idx, row in enumerate(reader, start=2):
            nid = (row.get("node_id") or "").strip()
            if not nid:
                errors.append(f"nodes.csv dong {idx}: node_id bi trong.")
                continue
            if nid in nodes:
                errors.append(f"nodes.csv dong {idx}: trung node_id '{nid}'.")
                continue

            for col in ("name", "description", "syllabus_text", "domain", "lang"):
                if not (row.get(col) or "").strip():
                    errors.append(f"nodes.csv dong {idx} ({nid}): cot '{col}' bi trong.")

            lang = (row.get("lang") or "").strip().lower()
            if lang not in {"vi", "en"}:
                errors.append(
                    f"nodes.csv dong {idx} ({nid}): lang='{lang}' khong hop le (chi nhan 'vi' hoac 'en')."
                )

            chap = (row.get("chapter_order") or "").strip()
            try:
                if int(chap) < 1:
                    errors.append(f"nodes.csv dong {idx} ({nid}): chapter_order phai >= 1.")
            except ValueError:
                errors.append(
                    f"nodes.csv dong {idx} ({nid}): chapter_order='{chap}' khong phai so nguyen."
                )

            nodes[nid] = row

    return nodes, errors


def load_edges(
    edges_path: Path, valid_node_ids: set[str]
) -> tuple[list[tuple[str, str]], list[str]]:
    """Load and validate prerequisite directed edges."""
    errors: list[str] = []
    edges: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    if not edges_path.exists():
        return edges, [f"Khong tim thay file edges: {edges_path}"]

    with edges_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return edges, [f"File edges rong: {edges_path}"]

        missing = [c for c in REQUIRED_EDGE_COLS if c not in reader.fieldnames]
        if missing:
            return edges, [f"Thieu cot bat buoc trong edges.csv: {missing}"]

        for idx, row in enumerate(reader, start=2):
            src = (row.get("source_id") or "").strip()
            dst = (row.get("target_id") or "").strip()
            if not src or not dst:
                errors.append(f"edges.csv dong {idx}: source_id hoac target_id bi trong.")
                continue
            if src not in valid_node_ids:
                errors.append(f"edges.csv dong {idx}: source_id '{src}' khong ton tai trong nodes.csv.")
            if dst not in valid_node_ids:
                errors.append(f"edges.csv dong {idx}: target_id '{dst}' khong ton tai trong nodes.csv.")
            if src == dst:
                errors.append(f"edges.csv dong {idx}: canh tu khuyen khong hop le ({src} -> {dst}).")
                continue
            if (src, dst) in seen:
                errors.append(f"edges.csv dong {idx}: trung canh ({src} -> {dst}).")
                continue
            seen.add((src, dst))
            edges.append((src, dst))

    for src, dst in edges:
        if (dst, src) in seen and src < dst:
            errors.append(f"Canh doi xung hai chieu vi pham DAG: {src} <-> {dst}.")

    return edges, errors


def find_cycle(node_ids: list[str], adj: dict[str, list[str]]) -> list[str] | None:
    """Detect a directed cycle using 3-color DFS and return the cycle path if found."""
    state: dict[str, int] = {}  # 0/absent=unvisited, 1=visiting, 2=done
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

    for nid in node_ids:
        if state.get(nid, 0) == 0:
            cyc = dfs(nid)
            if cyc is not None:
                return cyc
    return None


def longest_chain_depth(node_ids: list[str], adj: dict[str, list[str]]) -> int:
    """Compute longest directed path length (in edges) in a validated DAG."""
    memo: dict[str, int] = {}

    def depth(u: str) -> int:
        if u in memo:
            return memo[u]
        neighbors = adj.get(u, [])
        best = 1 + max((depth(v) for v in neighbors), default=-1)
        memo[u] = best
        return best

    return max((depth(nid) for nid in node_ids), default=0)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Validate prerequisite graph CSVs as a strict DAG.")
    parser.add_argument("--nodes", required=True, type=Path, help="Path to nodes.csv")
    parser.add_argument("--edges", required=True, type=Path, help="Path to edges.csv")
    args = parser.parse_args()

    nodes, node_errors = load_nodes(args.nodes)
    edges, edge_errors = load_edges(args.edges, set(nodes.keys()))
    all_errors = node_errors + edge_errors

    adj: dict[str, list[str]] = defaultdict(list)
    for src, dst in edges:
        if src in nodes and dst in nodes:
            adj[src].append(dst)

    if not all_errors:
        cycle = find_cycle(list(nodes.keys()), adj)
        if cycle is not None:
            names = [f"{nid}({nodes[nid]['name']})" for nid in cycle]
            all_errors.append("Phat hien chu trinh vi pham DAG: " + " -> ".join(names))

    if all_errors:
        print("[FAIL] Do thi khong dat chuan DAG:")
        for err in all_errors:
            print(f"  - {err}")
        return 1

    lang_counts = Counter((row["lang"].strip().lower() for row in nodes.values()))
    max_depth = longest_chain_depth(list(nodes.keys()), adj)
    isolated = sum(
        1
        for nid in nodes
        if not adj.get(nid) and all(dst != nid for _, dst in edges)
    )

    print("[PASS] Do thi dat chuan DAG.")
    print(f"  - Tong so nut: {len(nodes)} (vi={lang_counts.get('vi', 0)}, en={lang_counts.get('en', 0)})")
    print(f"  - Tong so canh tien quyet: {len(edges)}")
    print(f"  - Do sau chuoi tien quyet dai nhat: {max_depth} canh")
    print(f"  - So nut co lap (bac 0): {isolated}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

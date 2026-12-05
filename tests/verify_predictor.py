"""End-to-end verification tests for PrerequisitePredictor, Cold-Start, DAG check, and PyVis rendering."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import render_pyvis_graph
from predictor import PrerequisitePredictor


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("1) Loading GATv2 predictor on hutech_cntt...")
    pred_vi = PrerequisitePredictor(dataset_id="hutech_cntt", model_name="GATv2")

    # Case 1: Forward pair MTH_17 (Đạo hàm riêng và Gradient) -> AI_09 (Gradient Descent)
    res_fwd = pred_vi.predict_pair("MTH_17", "AI_09", threshold=0.50)
    print("   Forward MTH_17 -> AI_09:", res_fwd["p_ab"], "vs rev:", res_fwd["p_ba"], "| rel:", res_fwd["relation"])
    assert res_fwd["asymmetry_gap"] > 1e-4, "Asymmetry gap too small!"
    assert res_fwd["p_ab"] > res_fwd["p_ba"], "Expected P(MTH_17 -> AI_09) > P(AI_09 -> MTH_17)"

    # Case 2: Reversed pair
    res_rev = pred_vi.predict_pair("AI_24", "MTH_17", threshold=0.50)
    print("   Reversed AI_24 vs MTH_17:", res_rev["p_ab"], "vs", res_rev["p_ba"], "| rel:", res_rev["relation"])
    assert res_rev["asymmetry_gap"] > 1e-4

    # Case 3: Unseen Cold-start concept
    unseen_b = {
        "node_id": "NEW_VLM",
        "name": "Mô hình Ngôn ngữ Đa phương thức (VLM)",
        "description": "Kiến trúc kết hợp bộ mã hóa hình ảnh với Transformer và cơ chế Attention.",
        "syllabus_text": "Chuyên đề AI nâng cao - Chương 14: Kết hợp Vision Encoder và LLM Transformer.",
        "chapter_order": 14,
        "lang": "vi",
    }
    res_cold = pred_vi.predict_pair("AI_19", unseen_b, threshold=0.50)
    print("   Cold-start AI_19 vs NEW_VLM:", res_cold["p_ab"], "vs", res_cold["p_ba"], "| bridges:", len(res_cold["bridges_b"]))
    assert res_cold["asymmetry_gap"] > 1e-4

    # Case 4: Semi-automatic map suggestion + DAG check + PyVis HTML
    sample_nodes = [
        {**pred_vi.nodes_by_id[nid], "is_custom": False}
        for nid in ["PRG_01", "PRG_03", "PRG_04", "PRG_05", "PRG_08", "PRG_16"]
    ]
    suggestions = pred_vi.suggest_concept_map([n["node_id"] for n in sample_nodes], threshold=0.50)
    print("   Suggested edges count:", len(suggestions))
    assert len(suggestions) >= 1

    dag_ok = PrerequisitePredictor.check_dag(
        ["A", "B", "C"],
        [{"source_id": "A", "target_id": "B"}, {"source_id": "B", "target_id": "C"}],
    )
    assert dag_ok["is_dag"] is True and dag_ok["topological_order"] == ["A", "B", "C"]

    dag_cyc = PrerequisitePredictor.check_dag(
        ["A", "B", "C"],
        [
            {"source_id": "A", "target_id": "B"},
            {"source_id": "B", "target_id": "C"},
            {"source_id": "C", "target_id": "A"},
        ],
    )
    assert dag_cyc["is_dag"] is False and len(dag_cyc["cycle"]) >= 3

    html_out = render_pyvis_graph(sample_nodes, suggestions, [])
    assert "<html" in html_out.lower() and "vis-network" in html_out.lower()
    print("   PyVis HTML generated cleanly:", len(html_out), "chars")

    # Case 5: Syllabus extraction & benchmark_en check
    extracted = PrerequisitePredictor.extract_concepts_from_syllabus(
        "Chương 1: Biến và kiểu dữ liệu\nChương 2: Vòng lặp\nChương 3: Đệ quy"
    )
    assert len(extracted) == 3

    print("2) Loading GraphSAGE predictor on benchmark_en (Yale LectureBank)...")
    pred_en = PrerequisitePredictor(dataset_id="benchmark_en", model_name="GraphSAGE")
    res_en = pred_en.predict_pair("LB_4", "LB_7", threshold=0.50)
    print("   LectureBank LB_4 -> LB_7:", res_en["p_ab"], "vs", res_en["p_ba"])
    assert res_en["asymmetry_gap"] > 1e-4

    print("ALL VERIFICATION CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""PreGraph Studio — Hệ thống Dự đoán Quan hệ Tiên quyết và Bản đồ Khái niệm Bán tự động."""

import csv
import hashlib
import html
import io
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import MODEL_NAMES, load_datasets_registry
from predictor import PrerequisitePredictor

st.set_page_config(
    page_title="PreGraph Studio — Dự đoán Quan hệ Tiên quyết GNN & LLM",
    page_icon="🕸️",
    layout="wide",
)


@st.cache_resource(show_spinner="Đang nạp mô hình GNN & Sentence-Embedding Transformer...")
def load_preset_predictor(dataset_id: str, model_name: str) -> PrerequisitePredictor:
    return PrerequisitePredictor(dataset_id=dataset_id, model_name=model_name)


def load_ablation_data(artifacts_dir: Path) -> dict[str, Any]:
    """Load ablation study and inductive cold-start metrics if available."""
    ab_path = artifacts_dir / "ablation.json"
    if ab_path.exists():
        return json.loads(ab_path.read_text(encoding="utf-8"))
    return {}


def render_pyvis_graph(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    cycle_nodes: list[str],
) -> str:
    """Render an interactive directed concept map HTML string via PyVis with escaped tooltips."""
    net = Network(
        height="500px",
        width="100%",
        directed=True,
        bgcolor="#ffffff",
        font_color="#0f172a",
    )
    net.set_options(
        """
        {
          "layout": {"improvedLayout": true},
          "physics": {
            "enabled": true,
            "barnesHut": {"gravitationalConstant": -3200, "springLength": 145, "springConstant": 0.04}
          },
          "edges": {"smooth": {"type": "curvedCW", "roundness": 0.15}, "arrows": {"to": {"enabled": true, "scaleFactor": 0.9}}},
          "interaction": {"hover": true, "navigationButtons": true, "zoomView": true}
        }
        """
    )

    cycle_pairs = set()
    if len(cycle_nodes) >= 2:
        for i in range(len(cycle_nodes) - 1):
            cycle_pairs.add((cycle_nodes[i], cycle_nodes[i + 1]))

    for node in nodes:
        nid = str(node["node_id"])
        raw_name = str(node["name"])
        esc_name = html.escape(raw_name)
        esc_nid = html.escape(nid)
        esc_desc = html.escape(str(node.get("description", "")))
        esc_chap = html.escape(str(node.get("chapter_order", 1)))

        is_custom = bool(node.get("is_custom", False))
        in_cycle = nid in cycle_nodes
        color = "#fecaca" if in_cycle else ("#ddd6fe" if is_custom else "#dbeafe")
        border = "#dc2626" if in_cycle else ("#7c3aed" if is_custom else "#2563eb")
        title = (
            f"<b>{esc_name}</b> ({esc_nid})<br>"
            f"<i>Chương/Module:</i> {esc_chap}<br>"
            f"{esc_desc}"
        )
        net.add_node(
            nid,
            label=raw_name,
            title=title,
            shape="box",
            color={"background": color, "border": border, "highlight": {"background": "#fef08a", "border": "#ca8a04"}},
            font={"size": 14, "face": "Segoe UI"},
            margin=8,
        )

    for edge in edges:
        src = str(edge["source_id"])
        dst = str(edge["target_id"])
        status = edge.get("status", "suggested")
        conf = float(edge.get("confidence", 1.0))
        is_cycle_edge = (src, dst) in cycle_pairs

        if is_cycle_edge:
            color = "#dc2626"
            dashes = False
            width = 3.0
            edge_label = "Vòng lặp!"
        elif status == "approved":
            color = "#16a34a"
            dashes = False
            width = 2.6
            edge_label = "Đã duyệt" if conf >= 0.999 else f"✓ {conf*100:.0f}%"
        else:
            color = "#f97316"
            dashes = True
            width = 2.0
            edge_label = f"{conf*100:.0f}%"

        esc_src_name = html.escape(str(edge.get("source_name", src)))
        esc_dst_name = html.escape(str(edge.get("target_name", dst)))
        net.add_edge(
            src,
            dst,
            label=edge_label,
            color=color,
            dashes=dashes,
            width=width,
            title=f"{esc_src_name} → {esc_dst_name} ({conf*100:.1f}%)",
        )

    return net.generate_html()


def init_map_state(predictor: PrerequisitePredictor, context_key: str) -> None:
    """Initialize or reset Tab 3 session state when switching dataset/organization."""
    if st.session_state.get("map_context_key") != context_key:
        st.session_state["map_context_key"] = context_key
        default_domains = sorted(predictor.nodes_df["domain"].astype(str).unique().tolist())
        if "programming" in default_domains:
            starter_df = predictor.nodes_df[predictor.nodes_df["domain"] == "programming"].head(12)
        else:
            starter_df = predictor.nodes_df.head(12)
        st.session_state["map_nodes"] = [
            {**row.to_dict(), "is_custom": False} for _, row in starter_df.iterrows()
        ]
        st.session_state["map_edges"] = []
        st.session_state.pop("dag_gate_msg", None)


def check_approved_dag_candidate(
    node_ids: list[str], candidate_edges: list[dict[str, Any]]
) -> tuple[bool, list[str]]:
    """Validate whether approved edges in candidate_edges form a strict DAG."""
    approved_only = [e for e in candidate_edges if e.get("status") == "approved"]
    res = PrerequisitePredictor.check_dag(node_ids, approved_only)
    return bool(res["is_dag"]), list(res["cycle"])


def main() -> None:
    st.title("🕸️ PreGraph Studio")
    st.caption(
        "Hệ thống Dự đoán Quan hệ Tiên quyết Có hướng & Kiến tạo Bản đồ Khái niệm Bán tự động bằng GNN + Sentence-Embedding Transformer"
    )

    registry = load_datasets_registry()
    preset_entries = registry.get("datasets", [])
    preset_options = {entry["display_name"]: entry["id"] for entry in preset_entries}
    custom_option_label = "➕ Tải lên đề cương trường / tổ chức khác (CSV)"

    with st.sidebar:
        st.header("⚙️ Cấu hình Tổ chức & Mô hình")
        source_choice = st.selectbox(
            "Chọn Bộ dữ liệu / Tổ chức",
            options=list(preset_options.keys()) + [custom_option_label],
            index=0,
        )

        is_custom_org = source_choice == custom_option_label
        custom_nodes_df: pd.DataFrame | None = None
        custom_edges_df: pd.DataFrame | None = None
        custom_org_name = "Tổ chức tùy chỉnh"
        upload_hash = "none"

        if is_custom_org:
            custom_org_name = st.text_input("Tên trường / tổ chức", value="Khoa CNTT - Tổ chức mới")
            base_lang = st.radio(
                "Ngôn ngữ chính của đề cương",
                options=["vi", "en"],
                format_func=lambda x: (
                    "Tiếng Việt (transfer từ trọng số CNTT HUTECH)"
                    if x == "vi"
                    else "Tiếng Anh (transfer từ trọng số LectureBank)"
                ),
            )
            dataset_id = "hutech_cntt" if base_lang == "vi" else "benchmark_en"

            up_nodes = st.file_uploader("Tải lên nodes.csv (7 cột chuẩn)", type=["csv"])
            up_edges = st.file_uploader("Tải lên edges.csv (tùy chọn)", type=["csv"])

            if up_nodes is not None:
                nodes_bytes = up_nodes.getvalue()
                hasher = hashlib.md5(nodes_bytes)
                custom_nodes_df = pd.read_csv(io.BytesIO(nodes_bytes), encoding="utf-8-sig")
                if up_edges is not None:
                    edges_bytes = up_edges.getvalue()
                    hasher.update(edges_bytes)
                    custom_edges_df = pd.read_csv(io.BytesIO(edges_bytes), encoding="utf-8-sig")
                upload_hash = hasher.hexdigest()[:12]
                errs = PrerequisitePredictor.validate_uploaded_tables(custom_nodes_df, custom_edges_df)
                if errs:
                    for e in errs:
                        st.error(e)
                    st.stop()
                else:
                    st.success(f"Dữ liệu hợp lệ: {len(custom_nodes_df)} khái niệm, chuẩn DAG!")
            else:
                st.info("Hãy tải file `nodes.csv` của tổ chức bạn, hoặc chọn bộ dữ liệu nạp sẵn ở trên.")
        else:
            dataset_id = preset_options[source_choice]

        model_name = st.selectbox(
            "Chọn Kiến trúc GNN",
            options=list(MODEL_NAMES),
            index=MODEL_NAMES.index("GATv2"),
        )

        if is_custom_org and custom_nodes_df is not None:
            predictor = PrerequisitePredictor(
                dataset_id=dataset_id,
                model_name=model_name,
                custom_nodes_df=custom_nodes_df,
                custom_edges_df=custom_edges_df,
                custom_label=custom_org_name,
            )
            context_key = f"custom::{custom_org_name}::{upload_hash}"
        else:
            predictor = load_preset_predictor(dataset_id, model_name)
            context_key = f"preset::{dataset_id}"

        init_map_state(predictor, context_key)

        st.divider()
        st.subheader("📊 Tóm tắt Nguồn tri thức")
        st.write(f"**Tổ chức:** {predictor.display_name}")
        st.write(f"**Ngôn ngữ:** {'Tiếng Việt' if predictor.lang == 'vi' else 'Tiếng Anh'}")
        st.write(f"**Số nút khái niệm:** {len(predictor.nodes_df)}")
        st.write(f"**Số cạnh tiên quyết:** {len(predictor.edges_df)}")

        model_metrics = predictor.metrics_data.get("models", {}).get(model_name, {})
        if model_metrics:
            st.divider()
            st.subheader(f"🧠 Hiệu năng {model_name} (5 seeds)")
            c1, c2 = st.columns(2)
            c1.metric("AUC", f"{model_metrics['auc']:.4f}")
            c2.metric("DirAcc", f"{model_metrics['direction_accuracy']*100:.1f}%")

    tab1, tab2, tab3 = st.tabs(
        [
            "📊 Thực nghiệm 5-Seed & Ablation Study",
            "🔍 PoC Dự đoán 2 Khái niệm",
            "🗺️ Bản đồ Khái niệm Bán tự động",
        ]
    )

    # =====================================================================
    # TAB 1: 4 MODELS x 4 METRICS BENCHMARK + ABLATION + COLD-START
    # =====================================================================
    with tab1:
        st.subheader(f"Thực nghiệm Chống rò rỉ (5 Seeds): {predictor.display_name}")
        if is_custom_org and custom_nodes_df is not None:
            st.warning(
                "⚠️ **Lưu ý:** Dữ liệu bạn vừa tải lên đang chạy ở chế độ suy luận chuyển giao (*Transfer Inference*). "
                "Các chỉ số bên dưới là kết quả đánh giá của **bộ trọng số pretrained nền**, không phải kết quả đo trên dữ liệu bạn vừa tải lên."
            )

        st.caption(
            "Bộ mã hóa văn bản cục bộ: Pretrained Multilingual Sentence-Embedding Transformer "
            "(`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384 chiều) • "
            "Protocol: Không dùng nhãn Val/Test khi sinh mẫu âm Train."
        )

        models_dict = predictor.metrics_data.get("models", {})
        if models_dict:
            rows = []
            for m_name in MODEL_NAMES:
                entry = models_dict.get(m_name, {})
                rows.append(
                    {
                        "Mô hình": m_name,
                        "AUC": entry.get("auc", 0.0),
                        "AUC_std": entry.get("auc_std", 0.0),
                        "AP": entry.get("ap", 0.0),
                        "AP_std": entry.get("ap_std", 0.0),
                        "F1": entry.get("f1", 0.0),
                        "F1_std": entry.get("f1_std", 0.0),
                        "DirAcc": entry.get("direction_accuracy", 0.0),
                        "DirAcc_std": entry.get("direction_accuracy_std", 0.0),
                        "AUC (Đảo chiều)": entry.get("auc_reversed_only", 0.0),
                        "AUC (Ngẫu nhiên)": entry.get("auc_random_only", 0.0),
                        "Bất đối xứng": "Đạt" if entry.get("asymmetry_verified") else "Chưa đạt",
                    }
                )
            df_metrics = pd.DataFrame(rows)

            best_auc_row = df_metrics.loc[df_metrics["AUC"].idxmax()]
            best_dir_row = df_metrics.loc[df_metrics["DirAcc"].idxmax()]
            best_f1_row = df_metrics.loc[df_metrics["F1"].idxmax()]
            split_info = predictor.metrics_data.get("split", {})

            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "AUC cao nhất (Mean±Std)",
                f"{best_auc_row['AUC']:.4f} ± {best_auc_row['AUC_std']:.3f}",
                str(best_auc_row["Mô hình"]),
            )
            k2.metric(
                "Direction Accuracy cao nhất",
                f"{best_dir_row['DirAcc']*100:.2f}% ± {best_dir_row['DirAcc_std']*100:.1f}%",
                str(best_dir_row["Mô hình"]),
            )
            k3.metric(
                "F1-Score cao nhất",
                f"{best_f1_row['F1']:.4f} ± {best_f1_row['F1_std']:.3f}",
                str(best_f1_row["Mô hình"]),
            )
            k4.metric(
                "Chia tập Train / Val / Test",
                f"{split_info.get('train', 0)} / {split_info.get('val', 0)} / {split_info.get('test', 0)}",
                "5 seeds độc lập",
            )

            fig = go.Figure()
            metric_specs = [
                ("AUC", "AUC", "AUC_std", "#2563eb"),
                ("AP", "AP", "AP_std", "#0891b2"),
                ("F1-Score", "F1", "F1_std", "#16a34a"),
                ("Direction Accuracy", "DirAcc", "DirAcc_std", "#ea580c"),
            ]
            for label, val_col, std_col, color in metric_specs:
                fig.add_trace(
                    go.Bar(
                        name=label,
                        x=df_metrics["Mô hình"],
                        y=df_metrics[val_col],
                        error_y=dict(type="data", array=df_metrics[std_col], visible=True),
                        text=[f"{v:.3f}" for v in df_metrics[val_col]],
                        textposition="auto",
                        marker_color=color,
                    )
                )
            fig.update_layout(
                barmode="group",
                yaxis=dict(range=[0, 1.10], title="Giá trị trung bình (5 seeds ± độ lệch chuẩn)"),
                xaxis=dict(title="4 Kiến trúc GNN + Sentence-Embedding Transformer"),
                height=420,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

            display_df = pd.DataFrame(
                {
                    "Mô hình": df_metrics["Mô hình"],
                    "AUC (Mean ± Std)": [f"{r['AUC']:.4f} ± {r['AUC_std']:.4f}" for _, r in df_metrics.iterrows()],
                    "AP (Mean ± Std)": [f"{r['AP']:.4f} ± {r['AP_std']:.4f}" for _, r in df_metrics.iterrows()],
                    "F1 (Mean ± Std)": [f"{r['F1']:.4f} ± {r['F1_std']:.4f}" for _, r in df_metrics.iterrows()],
                    "DirAcc (Mean ± Std)": [f"{r['DirAcc']:.4f} ± {r['DirAcc_std']:.4f}" for _, r in df_metrics.iterrows()],
                    "AUC (Mẫu đảo chiều)": [f"{r['AUC (Đảo chiều)']:.4f}" for _, r in df_metrics.iterrows()],
                    "AUC (Mẫu ngẫu nhiên)": [f"{r['AUC (Ngẫu nhiên)']:.4f}" for _, r in df_metrics.iterrows()],
                    "Bất đối xứng": df_metrics["Bất đối xứng"],
                }
            )
            st.dataframe(display_df, use_container_width=True, hide_index=True)

        ablation_data = load_ablation_data(predictor.artifacts_dir)
        if ablation_data:
            st.divider()
            ab_col, cs_col = st.columns([1.45, 1.0])
            with ab_col:
                st.markdown("#### 🔬 Nghiên cứu cắt bỏ (Ablation Study — 5 Seeds)")
                ab_rows = ablation_data.get("ablation", [])
                if ab_rows:
                    ab_df = pd.DataFrame(
                        [
                            {
                                "Biến thể thực nghiệm": r["variant"],
                                "AUC": f"{r['auc']:.4f} ± {r['auc_std']:.4f}",
                                "AP": f"{r['ap']:.4f} ± {r['ap_std']:.4f}",
                                "F1": f"{r['f1']:.4f} ± {r['f1_std']:.4f}",
                                "DirAcc": f"{r['direction_accuracy']:.4f} ± {r['direction_accuracy_std']:.4f}",
                            }
                            for r in ab_rows
                        ]
                    )
                    st.dataframe(ab_df, use_container_width=True, hide_index=True)
            with cs_col:
                st.markdown("#### 🧊 Kiểm chứng Cold-Start (Ẩn hoàn toàn 15% nút)")
                cs = ablation_data.get("cold_start_node_holdout", {})
                if cs:
                    st.info(
                        f"Đánh giá trung bình **{cs.get('avg_unseen_nodes', 0)} nút mới tinh** "
                        f"({cs.get('avg_cold_test_edges', 0)} cạnh test qua 5 seeds) bằng cầu nối Top-3 Cosine Bridge:"
                    )
                    c_a, c_b = st.columns(2)
                    c_a.metric("Cold-Start AUC", f"{cs.get('auc', 0):.4f} ± {cs.get('auc_std', 0):.3f}")
                    c_b.metric("Cold-Start DirAcc", f"{cs.get('direction_accuracy', 0)*100:.1f}% ± {cs.get('direction_accuracy_std', 0)*100:.1f}%")
                    c_c, c_d = st.columns(2)
                    c_c.metric("Cold-Start AP", f"{cs.get('ap', 0):.4f} ± {cs.get('ap_std', 0):.3f}")
                    c_d.metric("Cold-Start F1", f"{cs.get('f1', 0):.4f} ± {cs.get('f1_std', 0):.3f}")

    # =====================================================================
    # TAB 2: POC PAIRWISE DIRECTION PREDICTION (SUPPORTS COLD-START)
    # =====================================================================
    with tab2:
        st.subheader("PoC: Nhập hai khái niệm và dự đoán hướng quan hệ tiên quyết ($A \\to B$ vs $B \\to A$)")

        node_options = {
            f"{row['name']} ({row['node_id']})": str(row["node_id"])
            for _, row in predictor.nodes_df.iterrows()
        }
        option_labels = list(node_options.keys())

        st.markdown("**Kịch bản Demo nhanh cho Hội đồng:**")
        d1, d2, d3 = st.columns(3)
        if d1.button("📌 Ca 1: Cặp thuận chiều (Có sẵn)", use_container_width=True):
            if "MTH_17" in predictor.nodes_by_id and "AI_09" in predictor.nodes_by_id:
                st.session_state["poc_mode_a"] = "Chọn khái niệm có sẵn"
                st.session_state["poc_mode_b"] = "Chọn khái niệm có sẵn"
                st.session_state["poc_sel_a"] = f"{predictor.nodes_by_id['MTH_17']['name']} (MTH_17)"
                st.session_state["poc_sel_b"] = f"{predictor.nodes_by_id['AI_09']['name']} (AI_09)"
            elif len(predictor.edges_df) > 0:
                r0 = predictor.edges_df.iloc[0]
                s, t = str(r0["source_id"]), str(r0["target_id"])
                st.session_state["poc_mode_a"] = "Chọn khái niệm có sẵn"
                st.session_state["poc_mode_b"] = "Chọn khái niệm có sẵn"
                st.session_state["poc_sel_a"] = f"{predictor.nodes_by_id[s]['name']} ({s})"
                st.session_state["poc_sel_b"] = f"{predictor.nodes_by_id[t]['name']} ({t})"

        if d2.button("🔄 Ca 2: Cặp đảo chiều ngược", use_container_width=True):
            if "AI_24" in predictor.nodes_by_id and "MTH_17" in predictor.nodes_by_id:
                st.session_state["poc_mode_a"] = "Chọn khái niệm có sẵn"
                st.session_state["poc_mode_b"] = "Chọn khái niệm có sẵn"
                st.session_state["poc_sel_a"] = f"{predictor.nodes_by_id['AI_24']['name']} (AI_24)"
                st.session_state["poc_sel_b"] = f"{predictor.nodes_by_id['MTH_17']['name']} (MTH_17)"
            elif len(predictor.edges_df) > 1:
                r1 = predictor.edges_df.iloc[1]
                s, t = str(r1["source_id"]), str(r1["target_id"])
                st.session_state["poc_mode_a"] = "Chọn khái niệm có sẵn"
                st.session_state["poc_mode_b"] = "Chọn khái niệm có sẵn"
                st.session_state["poc_sel_a"] = f"{predictor.nodes_by_id[t]['name']} ({t})"
                st.session_state["poc_sel_b"] = f"{predictor.nodes_by_id[s]['name']} ({s})"

        if d3.button("✨ Ca 3: Khái niệm mới (Cold-start)", use_container_width=True):
            st.session_state["poc_mode_a"] = "Chọn khái niệm có sẵn"
            st.session_state["poc_mode_b"] = "Nhập khái niệm mới (Cold-start)"
            if "AI_19" in predictor.nodes_by_id:
                st.session_state["poc_sel_a"] = f"{predictor.nodes_by_id['AI_19']['name']} (AI_19)"
            elif option_labels:
                st.session_state["poc_sel_a"] = option_labels[0]
            st.session_state["poc_new_name_b"] = "Mô hình Ngôn ngữ Đa phương thức (VLM)"
            st.session_state["poc_new_desc_b"] = (
                "Kiến trúc kết hợp bộ mã hóa hình ảnh với Transformer và cơ chế Attention để suy luận đồng thời ảnh và văn bản."
            )
            st.session_state["poc_new_syl_b"] = "Chuyên đề AI nâng cao - Chương 14: Kết hợp Vision Encoder và LLM Transformer."
            st.session_state["poc_new_chap_b"] = 14

        col_a, col_b = st.columns(2)

        def concept_input_card(col, suffix: str, title: str, default_idx: int) -> str | dict[str, Any]:
            with col:
                st.markdown(f"### {title}")
                mode = st.radio(
                    f"Nguồn dữ liệu {title}",
                    options=["Chọn khái niệm có sẵn", "Nhập khái niệm mới (Cold-start)"],
                    key=f"poc_mode_{suffix}",
                    horizontal=True,
                )
                if mode == "Chọn khái niệm có sẵn":
                    if f"poc_sel_{suffix}" not in st.session_state or st.session_state[f"poc_sel_{suffix}"] not in option_labels:
                        st.session_state[f"poc_sel_{suffix}"] = option_labels[min(default_idx, len(option_labels) - 1)]
                    sel_label = st.selectbox(f"Khái niệm {suffix.upper()}", options=option_labels, key=f"poc_sel_{suffix}")
                    nid = node_options[sel_label]
                    row = predictor.nodes_by_id[nid]
                    st.caption(f"**Mô tả:** {row['description']}")
                    st.caption(f"**Giáo trình:** {row['syllabus_text']} (Chương {row['chapter_order']})")
                    return nid
                else:
                    c_name = st.text_input("Tên khái niệm mới", value=st.session_state.get(f"poc_new_name_{suffix}", "Khái niệm mới"), key=f"poc_new_name_{suffix}")
                    c_desc = st.text_area("Mô tả ngắn", value=st.session_state.get(f"poc_new_desc_{suffix}", ""), height=75, key=f"poc_new_desc_{suffix}")
                    c_syl = st.text_input("Đoạn giáo trình / ngữ cảnh", value=st.session_state.get(f"poc_new_syl_{suffix}", ""), key=f"poc_new_syl_{suffix}")
                    c_chap = st.number_input("Thứ tự chương", min_value=1, max_value=50, value=int(st.session_state.get(f"poc_new_chap_{suffix}", 10)), key=f"poc_new_chap_{suffix}")
                    return {
                        "node_id": f"NEW_{suffix.upper()}",
                        "name": c_name,
                        "description": c_desc,
                        "syllabus_text": c_syl,
                        "chapter_order": int(c_chap),
                        "lang": predictor.lang,
                    }

        concept_a = concept_input_card(col_a, "a", "Khái niệm A", 0)
        concept_b = concept_input_card(col_b, "b", "Khái niệm B", min(4, max(0, len(option_labels) - 1)))

        thr_poc = st.slider(
            "Ngưỡng điểm dự đoán kết luận θ",
            min_value=0.30,
            max_value=0.85,
            value=float(predictor.best_threshold),
            step=0.05,
        )

        if st.button("🚀 Dự đoán chiều quan hệ tiên quyết", type="primary", use_container_width=True):
            res = predictor.predict_pair(concept_a, concept_b, threshold=thr_poc)
            st.divider()

            if res["relation"] == "A_TO_B":
                st.success(f"### Kết luận: {res['conclusion']}  ($A \\to B$)")
            elif res["relation"] == "B_TO_A":
                st.info(f"### Kết luận: {res['conclusion']}  ($B \\to A$)")
            else:
                st.warning(f"### Kết luận: {res['conclusion']}")

            m1, m2, m3 = st.columns(3)
            m1.metric("Điểm dự đoán A → B", f"{res['p_ab']*100:.2f}%")
            m2.metric("Điểm dự đoán B → A", f"{res['p_ba']*100:.2f}%")
            m3.metric("Độ chênh bất đối xứng", f"{res['asymmetry_gap']*100:.2f}%")

            st.write("**So sánh trực quan hai chiều:**")
            st.write(f"Chiều thuận `{res['concept_a']['name']} → {res['concept_b']['name']}`:")
            st.progress(min(max(res["p_ab"], 0.0), 1.0))
            st.write(f"Chiều nghịch `{res['concept_b']['name']} → {res['concept_a']['name']}`:")
            st.progress(min(max(res["p_ba"], 0.0), 1.0))

            if res["ground_truth"] != "unknown":
                gt_map = {
                    "A_TO_B": "Nhãn gốc trong dữ liệu: A → B",
                    "B_TO_A": "Nhãn gốc trong dữ liệu: B → A",
                    "NO_DIRECT_EDGE": "Nhãn gốc trong dữ liệu: Không có cạnh trực tiếp",
                }
                st.caption(f"🔎 {gt_map.get(res['ground_truth'], res['ground_truth'])}")

            if res["bridges_a"] or res["bridges_b"]:
                with st.expander("🌉 Cầu nối ngữ nghĩa Top-3 cho Khái niệm mới (Heuristic Inductive Bridge)"):
                    if res["bridges_a"]:
                        st.write(f"**Khái niệm A ({res['concept_a']['name']})** nối tạm tới:")
                        st.dataframe(pd.DataFrame(res["bridges_a"]), use_container_width=True, hide_index=True)
                    if res["bridges_b"]:
                        st.write(f"**Khái niệm B ({res['concept_b']['name']})** nối tạm tới:")
                        st.dataframe(pd.DataFrame(res["bridges_b"]), use_container_width=True, hide_index=True)

    # =====================================================================
    # TAB 3: SEMI-AUTOMATIC CONCEPT MAP BUILDER (WITH HARD DAG GATE)
    # =====================================================================
    with tab3:
        st.subheader("Xây dựng Bản đồ Khái niệm Bán tự động (AI Gợi ý — Giảng viên Duyệt & Chặn Chu trình)")

        if "dag_gate_msg" in st.session_state:
            lvl, msg_txt = st.session_state.pop("dag_gate_msg")
            if lvl == "error":
                st.error(msg_txt)
            elif lvl == "success":
                st.success(msg_txt)
            else:
                st.warning(msg_txt)

        left_ctrl, right_graph = st.columns([1.05, 1.55])

        with left_ctrl:
            st.markdown("#### 1️⃣ Khởi tạo tập Khái niệm (Nút)")
            all_domains = sorted(predictor.nodes_df["domain"].astype(str).unique().tolist())
            sel_domain = st.selectbox("Nạp nhanh theo môn / nhóm", options=["(Chọn thủ công)"] + all_domains)
            if sel_domain != "(Chọn thủ công)" and st.button("📥 Nạp các khái niệm thuộc nhóm này", use_container_width=True):
                dom_df = predictor.nodes_df[predictor.nodes_df["domain"].astype(str) == sel_domain].head(18)
                st.session_state["map_nodes"] = [{**r.to_dict(), "is_custom": False} for _, r in dom_df.iterrows()]
                st.session_state["map_edges"] = []
                st.rerun()

            with st.expander("➕ Thêm khái niệm mới hoặc Dán đoạn đề cương"):
                new_n_name = st.text_input("Tên khái niệm mới", key="tab3_new_name")
                new_n_desc = st.text_input("Mô tả ngắn", key="tab3_new_desc")
                new_n_chap = st.number_input("Chương", min_value=1, max_value=50, value=1, key="tab3_new_chap")
                if st.button("Thêm 1 nút mới", use_container_width=True) and new_n_name.strip():
                    nid = f"USR_{len(st.session_state['map_nodes']) + 1:02d}"
                    st.session_state["map_nodes"].append(
                        {
                            "node_id": nid,
                            "name": new_n_name.strip(),
                            "description": new_n_desc.strip() or new_n_name.strip(),
                            "syllabus_text": new_n_desc.strip() or new_n_name.strip(),
                            "chapter_order": int(new_n_chap),
                            "domain": "custom",
                            "lang": predictor.lang,
                            "is_custom": True,
                        }
                    )
                    st.rerun()

                st.divider()
                raw_syl = st.text_area(
                    "Hoặc dán danh sách mục lục / đề cương môn học (mỗi dòng 1 khái niệm)",
                    placeholder="Chương 1: Biến và kiểu dữ liệu\nChương 2: Cấu trúc rẽ nhánh\nChương 3: Vòng lặp\nChương 4: Hàm và Đệ quy",
                    height=110,
                )
                if st.button("🪄 Tách khái niệm từ giáo trình", use_container_width=True) and raw_syl.strip():
                    extracted = PrerequisitePredictor.extract_concepts_from_syllabus(raw_syl, lang=predictor.lang)
                    if extracted:
                        st.session_state["map_nodes"] = [{**c, "is_custom": True} for c in extracted]
                        st.session_state["map_edges"] = []
                        st.rerun()

            st.caption(f"Đang có **{len(st.session_state['map_nodes'])}** khái niệm trên bản đồ.")

            st.markdown("#### 2️⃣ AI Gợi ý liên kết tiên quyết")
            thr_suggest = st.slider("Ngưỡng điểm tin cậy gợi ý", 0.40, 0.90, 0.65, 0.05)
            if st.button("✨ AI Gợi ý bản đồ tiên quyết", type="primary", use_container_width=True):
                map_nodes = st.session_state["map_nodes"]
                query_items: list[str | dict[str, Any]] = [
                    n["node_id"] if not n.get("is_custom") and n["node_id"] in predictor.id_to_idx else n
                    for n in map_nodes
                ]
                suggested = predictor.suggest_concept_map(query_items, threshold=thr_suggest, max_edges=45)
                approved_only = [e for e in st.session_state["map_edges"] if e["status"] == "approved"]
                approved_pairs = {(e["source_id"], e["target_id"]) for e in approved_only}
                merged = list(approved_only)
                for e in suggested:
                    if (e["source_id"], e["target_id"]) not in approved_pairs:
                        merged.append(e)
                st.session_state["map_edges"] = merged
                st.rerun()

            st.markdown("#### 3️⃣ Giảng viên tinh chỉnh (Hard DAG Gate)")
            cur_nodes = st.session_state["map_nodes"]
            id_to_name_map = {str(n["node_id"]): str(n["name"]) for n in cur_nodes}
            cur_ids = list(id_to_name_map.keys())

            if len(cur_ids) >= 2:
                mc1, mc2, mc3 = st.columns([1.2, 1.2, 0.8])
                man_src = mc1.selectbox("Tiên quyết (A)", options=cur_ids, format_func=lambda x: id_to_name_map[x], key="man_src")
                man_dst = mc2.selectbox("Phụ thuộc (B)", options=cur_ids, index=min(1, len(cur_ids) - 1), format_func=lambda x: id_to_name_map[x], key="man_dst")
                if mc3.button("➕ Nối", use_container_width=True):
                    if man_src == man_dst:
                        st.session_state["dag_gate_msg"] = ("error", "⛔ Không thể tự nối khái niệm vào chính nó.")
                        st.rerun()
                    else:
                        exists = any(
                            e["source_id"] == man_src and e["target_id"] == man_dst
                            for e in st.session_state["map_edges"]
                        )
                        if not exists:
                            candidate = list(st.session_state["map_edges"]) + [
                                {
                                    "source_id": man_src,
                                    "source_name": id_to_name_map[man_src],
                                    "target_id": man_dst,
                                    "target_name": id_to_name_map[man_dst],
                                    "confidence": 1.0,
                                    "status": "approved",
                                }
                            ]
                            is_ok, cyc = check_approved_dag_candidate(cur_ids, candidate)
                            if not is_ok:
                                cyc_str = " → ".join(id_to_name_map.get(c, c) for c in cyc)
                                st.session_state["dag_gate_msg"] = (
                                    "error",
                                    f"⛔ DAG Gate đã chặn thao tác thêm cạnh vì gây chu trình: {cyc_str}",
                                )
                            else:
                                st.session_state["map_edges"] = candidate
                            st.rerun()

            cur_edges = st.session_state["map_edges"]
            if cur_edges:
                b1, b2 = st.columns(2)
                if b1.button("✅ Duyệt gợi ý hợp lệ (lọc chu trình)", use_container_width=True):
                    working = [dict(e) for e in st.session_state["map_edges"]]
                    approved_count = 0
                    skipped_count = 0
                    # Sort indices so highest-confidence suggestions are approved first.
                    sug_indices = sorted(
                        [i for i, e in enumerate(working) if e["status"] != "approved"],
                        key=lambda i: -float(working[i]["confidence"]),
                    )
                    for i in sug_indices:
                        working[i]["status"] = "approved"
                        is_ok, _ = check_approved_dag_candidate(cur_ids, working)
                        if is_ok:
                            approved_count += 1
                        else:
                            working[i]["status"] = "suggested"
                            skipped_count += 1
                    st.session_state["map_edges"] = working
                    if skipped_count > 0:
                        st.session_state["dag_gate_msg"] = (
                            "warning",
                            f"⚠️ Đã duyệt {approved_count} cạnh hợp lệ và tự động giữ lại {skipped_count} cạnh có nguy cơ tạo chu trình để giảng viên xem xét.",
                        )
                    else:
                        st.session_state["dag_gate_msg"] = (
                            "success",
                            f"✅ Đã duyệt toàn bộ {approved_count} cạnh gợi ý — đồ thị đạt chuẩn DAG!",
                        )
                    st.rerun()

                if b2.button("🗑️ Xóa toàn bộ cạnh", use_container_width=True):
                    st.session_state["map_edges"] = []
                    st.rerun()

                st.write("**Danh sách cạnh cần duyệt / chỉnh sửa:**")
                for idx, edge in enumerate(list(cur_edges)):
                    badge = "🟢" if edge["status"] == "approved" else "🟠"
                    ec1, ec2, ec3, ec4 = st.columns([3.2, 0.7, 0.7, 0.7])
                    ec1.markdown(
                        f"{badge} **{edge['source_name']}** → **{edge['target_name']}** "
                        f"(`{edge['confidence']*100:.0f}%`)"
                    )
                    if edge["status"] != "approved":
                        if ec2.button("✓", key=f"app_{idx}", help="Duyệt cạnh này"):
                            candidate = [dict(e) for e in st.session_state["map_edges"]]
                            candidate[idx]["status"] = "approved"
                            is_ok, cyc = check_approved_dag_candidate(cur_ids, candidate)
                            if not is_ok:
                                cyc_str = " → ".join(id_to_name_map.get(c, c) for c in cyc)
                                st.session_state["dag_gate_msg"] = (
                                    "error",
                                    f"⛔ DAG Gate chặn duyệt cạnh này vì tạo chu trình: {cyc_str}",
                                )
                            else:
                                st.session_state["map_edges"] = candidate
                            st.rerun()
                    else:
                        ec2.write("✓")

                    if ec3.button("⇄", key=f"rev_{idx}", help="Đảo chiều mũi tên"):
                        candidate = [dict(e) for e in st.session_state["map_edges"]]
                        e = candidate[idx]
                        e["source_id"], e["target_id"] = e["target_id"], e["source_id"]
                        e["source_name"], e["target_name"] = e["target_name"], e["source_name"]
                        if e["status"] == "approved":
                            is_ok, cyc = check_approved_dag_candidate(cur_ids, candidate)
                            if not is_ok:
                                cyc_str = " → ".join(id_to_name_map.get(c, c) for c in cyc)
                                st.session_state["dag_gate_msg"] = (
                                    "error",
                                    f"⛔ DAG Gate chặn đảo chiều vì tạo chu trình: {cyc_str}",
                                )
                                st.rerun()
                        st.session_state["map_edges"] = candidate
                        st.rerun()

                    if ec4.button("✕", key=f"del_{idx}", help="Xóa cạnh"):
                        st.session_state["map_edges"].pop(idx)
                        st.rerun()
            else:
                st.info("Bấm **'AI Gợi ý bản đồ tiên quyết'** hoặc tự nối cạnh thủ công ở trên.")

        with right_graph:
            cur_nodes = st.session_state["map_nodes"]
            cur_edges = st.session_state["map_edges"]
            all_dag_check = PrerequisitePredictor.check_dag(
                [str(n["node_id"]) for n in cur_nodes], cur_edges
            )
            approved_edges = [e for e in cur_edges if e.get("status") == "approved"]
            approved_dag_check = PrerequisitePredictor.check_dag(
                [str(n["node_id"]) for n in cur_nodes], approved_edges
            )

            st.markdown(
                "#### 🗺️ Bản đồ Tri thức Trực quan "
                "<span style='font-size:0.85em;'>(🟢 Nét liền xanh: Đã duyệt | 🟠 Nét đứt cam: AI gợi ý | 🔴 Đỏ: Vòng lặp)</span>",
                unsafe_allow_html=True,
            )

            graph_html = render_pyvis_graph(cur_nodes, cur_edges, all_dag_check["cycle"])
            components.html(graph_html, height=515, scrolling=True)

            st.markdown("#### 4️⃣ Kiểm tra chu trình (DAG Gate) & Xuất bản đồ")
            name_lookup = {str(n["node_id"]): str(n["name"]) for n in cur_nodes}

            if all_dag_check["is_dag"]:
                topo_names = [name_lookup.get(nid, nid) for nid in all_dag_check["topological_order"]]
                st.success("✅ **Hợp lệ (DAG):** Toàn bộ bản đồ (đã duyệt + gợi ý) không có chu trình nghịch lý!")
                with st.expander("📚 Xem thứ tự giảng dạy đề xuất (Topological Order)"):
                    st.write(" → ".join(topo_names))
            else:
                cyc_names = " → ".join(name_lookup.get(nid, nid) for nid in all_dag_check["cycle"])
                st.error(
                    f"⛔ **Phát hiện chu trình trong các cạnh đang hiển thị:** {cyc_names}. "
                    "Hãy xóa hoặc đảo chiều cạnh gợi ý màu đỏ trước khi xuất bản đồ chính thức."
                )

            export_allowed = bool(approved_dag_check["is_dag"] and all_dag_check["is_dag"])

            export_json = json.dumps(
                {
                    "organization": predictor.display_name,
                    "model_used": model_name,
                    "is_dag": export_allowed,
                    "nodes": cur_nodes,
                    "edges": cur_edges,
                },
                ensure_ascii=False,
                indent=2,
            )
            csv_buf = io.StringIO()
            writer = csv.writer(csv_buf)
            writer.writerow(["source_id", "source_name", "target_id", "target_name", "confidence", "status"])
            for e in cur_edges:
                writer.writerow([e["source_id"], e["source_name"], e["target_id"], e["target_name"], e["confidence"], e["status"]])

            ex1, ex2, ex3 = st.columns(3)
            ex1.download_button(
                "⬇️ Xuất JSON (DAG Chính thức)" if export_allowed else "🔒 Khóa xuất JSON (Còn vòng lặp)",
                data=export_json,
                file_name="concept_map.json",
                mime="application/json",
                disabled=not export_allowed,
                use_container_width=True,
            )
            ex2.download_button(
                "⬇️ Xuất CSV (DAG Chính thức)" if export_allowed else "🔒 Khóa xuất CSV (Còn vòng lặp)",
                data=csv_buf.getvalue(),
                file_name="concept_map_edges.csv",
                mime="text/csv",
                disabled=not export_allowed,
                use_container_width=True,
            )
            ex3.download_button(
                "⬇️ Xuất HTML Xem trước",
                data=graph_html,
                file_name="concept_map.html",
                mime="text/html",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()

"""Dynamic multi-agent workflow to build and DAG-validate bilingual prerequisite graph data."""

CURATION_SCHEMA = {
    "type": "object",
    "properties": {
        "domain": {"type": "string"},
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "node_id": {"type": "string"},
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "syllabus_text": {"type": "string"},
                    "chapter_order": {"type": "integer"},
                    "domain": {"type": "string"},
                    "lang": {"type": "string", "enum": ["vi", "en"]},
                },
                "required": [
                    "node_id",
                    "name",
                    "description",
                    "syllabus_text",
                    "chapter_order",
                    "domain",
                    "lang",
                ],
            },
        },
        "edges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source_id": {"type": "string"},
                    "target_id": {"type": "string"},
                },
                "required": ["source_id", "target_id"],
            },
        },
    },
    "required": ["domain", "nodes", "edges"],
}

DOMAIN_SPECS = [
    {
        "domain": "programming",
        "lang": "vi",
        "prefix": "PRG",
        "count": 30,
        "topic": "Nhập môn Lập trình, Cấu trúc dữ liệu & Giải thuật (tiếng Việt)",
    },
    {
        "domain": "math",
        "lang": "vi",
        "prefix": "MTH",
        "count": 25,
        "topic": "Toán cho AI: Giải tích, Đại số tuyến tính, Xác suất Thống kê (tiếng Việt)",
    },
    {
        "domain": "database",
        "lang": "vi",
        "prefix": "DBS",
        "count": 25,
        "topic": "Cơ sở dữ liệu, SQL, Thiết kế lược đồ & Hệ phân tán cơ bản (tiếng Việt)",
    },
    {
        "domain": "ml_dl",
        "lang": "vi",
        "prefix": "MLD",
        "count": 40,
        "topic": "Học máy, Học sâu, NLP/LLM và Mạng Nơ-ron Đồ thị GNN (tiếng Việt)",
    },
    {
        "domain": "cs_en",
        "lang": "en",
        "prefix": "ALC",
        "count": 40,
        "topic": "English CS & Machine Learning curriculum concepts aligned with AL-CPL / LectureBank",
    },
]

phase("Curate Domain Subgraphs")
log(f"Starting parallel curation across {len(DOMAIN_SPECS)} curriculum domains...")

subgraphs = await parallel(
    DOMAIN_SPECS,
    lambda spec: agent(
        prompt=(
            f"Read GEMINI.md and .agents/skills/curating-prerequisite-graph/SKILL.md.\n"
            f"Create a clean, pedagogically accurate prerequisite subgraph for domain='{spec['domain']}' "
            f"(lang='{spec['lang']}', node_id prefix='{spec['prefix']}_001'.., target ~{spec['count']} nodes).\n"
            f"Topic: {spec['topic']}.\n"
            f"Rules: every node must have meaningful description and realistic syllabus_text, chapter_order >= 1, "
            f"and edges source_id -> target_id MUST form a strict DAG with zero cycles."
        ),
        schema=CURATION_SCHEMA,
        role=f"Curate {spec['domain']} ({spec['lang']})",
    ),
)

phase("Merge & Validate DAG")
merge_report = await agent(
    prompt=(
        "Read .agents/skills/curating-prerequisite-graph/SKILL.md.\n"
        "Merge the curated domain subgraphs below into d:/DoAnCN/data/nodes.csv and d:/DoAnCN/data/edges.csv, "
        "add clear cross-domain prerequisite edges (e.g., math & programming -> ml_dl; English/Vietnamese parallel bridges where appropriate), "
        "and run:\n"
        "python .agents/skills/curating-prerequisite-graph/scripts/validate_dag.py --nodes data/nodes.csv --edges data/edges.csv\n"
        "Fix any cycle or schema issue until the validator exits with code 0 ([PASS]).\n\n"
        f"Curated subgraphs JSON:\n{subgraphs}"
    ),
    schema={
        "type": "object",
        "properties": {
            "total_nodes": {"type": "integer"},
            "total_edges": {"type": "integer"},
            "validator_passed": {"type": "boolean"},
            "summary": {"type": "string"},
        },
        "required": ["total_nodes", "total_edges", "validator_passed", "summary"],
    },
    role="Merge & Validate DAG",
)

log(f"Merge complete: {merge_report}")

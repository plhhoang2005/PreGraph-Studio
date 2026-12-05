"""Audit artifacts/metrics.json for 4-model x 4-metric completeness and asymmetry."""

import argparse
import json
import sys
from pathlib import Path

REQUIRED_MODELS = ("GCN", "GAT", "GATv2", "GraphSAGE")
REQUIRED_METRICS = ("auc", "ap", "f1", "direction_accuracy")


def audit_metrics(metrics_path: Path, min_dir_acc: float) -> list[str]:
    """Validate metrics JSON structure, ranges, and asymmetry check."""
    errors: list[str] = []
    if not metrics_path.exists():
        return [f"Khong tim thay file metrics: {metrics_path}"]

    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"File JSON khong hop le ({metrics_path}): {exc}"]

    if not isinstance(data, dict):
        return ["metrics.json phai la mot JSON object."]

    models_block = data.get("models", data)
    if not isinstance(models_block, dict):
        return ["Truong 'models' trong metrics.json khong hop le."]

    for model_name in REQUIRED_MODELS:
        if model_name not in models_block:
            errors.append(f"Thieu ket qua cua mo hinh '{model_name}'.")
            continue

        entry = models_block[model_name]
        if not isinstance(entry, dict):
            errors.append(f"Du lieu cua '{model_name}' khong phai object.")
            continue

        for metric_name in REQUIRED_METRICS:
            if metric_name not in entry:
                errors.append(f"Mo hinh '{model_name}' thieu chi tieu '{metric_name}'.")
                continue
            val = entry[metric_name]
            if not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 1.0):
                errors.append(
                    f"Chi tieu '{metric_name}' cua '{model_name}'={val} nam ngoai [0, 1]."
                )

        if "direction_accuracy" in entry and isinstance(entry["direction_accuracy"], (int, float)):
            if float(entry["direction_accuracy"]) < min_dir_acc:
                errors.append(
                    f"'{model_name}' co direction_accuracy={entry['direction_accuracy']:.4f} < {min_dir_acc:.2f} (nghi ngo loi decoder doi xung hoac thieu hard negative)."
                )

        if entry.get("asymmetry_verified") is not True:
            errors.append(
                f"'{model_name}' chua co co xac nhan bat doi xung 'asymmetry_verified: true' (P(A->B) != P(B->A))."
            )

    return errors


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Audit 4x4 evaluation metrics for PreGraph Studio.")
    parser.add_argument("--metrics", required=True, type=Path, help="Path to metrics.json")
    parser.add_argument(
        "--min-dir-acc",
        type=float,
        default=0.55,
        help="Minimum acceptable Direction Accuracy threshold (default: 0.55)",
    )
    args = parser.parse_args()

    errors = audit_metrics(args.metrics, args.min_dir_acc)
    if errors:
        print("[FAIL] Kiem toan metrics.json that bai:")
        for err in errors:
            print(f"  - {err}")
        return 1

    data = json.loads(args.metrics.read_text(encoding="utf-8"))
    models_block = data.get("models", data)
    print("[PASS] Du 4 mo hinh x 4 chi tieu va xac nhan bat doi xung:")
    for model_name in REQUIRED_MODELS:
        m = models_block[model_name]
        print(
            f"  - {model_name:10s} | AUC={m['auc']:.4f} | AP={m['ap']:.4f} | "
            f"F1={m['f1']:.4f} | DirAcc={m['direction_accuracy']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

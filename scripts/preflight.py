from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path


REQUIRED_MODULES = ["numpy", "PIL", "matplotlib", "tqdm"]
FORBIDDEN_IMPORTS = ["torch", "tensorflow", "jax", "autograd"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preflight checks before running HW1 training.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--project-dir", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def check_modules() -> list[dict[str, str]]:
    rows = []
    for module in REQUIRED_MODULES:
        rows.append({
            "module": module,
            "status": "ok" if importlib.util.find_spec(module) else "missing",
        })
    return rows


def check_dataset(data_dir: Path) -> dict:
    if not data_dir.exists():
        return {"status": "missing", "data_dir": str(data_dir), "class_counts": {}, "total": 0}

    class_counts = {}
    for class_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        count = sum(1 for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        class_counts[class_dir.name] = count
    total = sum(class_counts.values())
    status = "ok" if len(class_counts) == 10 and total > 0 and all(v > 0 for v in class_counts.values()) else "invalid"
    return {
        "status": status,
        "data_dir": str(data_dir),
        "class_counts": class_counts,
        "total": total,
    }


def check_forbidden_imports(project_dir: Path) -> list[dict[str, str | int]]:
    findings = []
    for path in sorted((project_dir / "src").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for line_no, line in enumerate(text.splitlines(), start=1):
            normalized = line.strip().lower()
            for name in FORBIDDEN_IMPORTS:
                if normalized.startswith(f"import {name}") or normalized.startswith(f"from {name}"):
                    findings.append({
                        "path": str(path.relative_to(project_dir)),
                        "line": line_no,
                        "import": name,
                    })
    return findings


def main() -> int:
    args = parse_args()
    project_dir = Path(args.project_dir).resolve()
    data_dir = Path(args.data_dir).resolve()
    payload = {
        "project_dir": str(project_dir),
        "module_checks": check_modules(),
        "dataset": check_dataset(data_dir),
        "forbidden_imports": check_forbidden_imports(project_dir),
    }
    payload["status"] = "ok"
    if any(row["status"] != "ok" for row in payload["module_checks"]):
        payload["status"] = "failed"
    if payload["dataset"]["status"] != "ok":
        payload["status"] = "failed"
    if payload["forbidden_imports"]:
        payload["status"] = "failed"

    output = Path(args.output) if args.output else project_dir / "preflight_summary.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if payload["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())


from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent
ANNOTATIONS_PATH = BASE_DIR / "eqa_annotations.jsonl"
DEFAULT_RESULTS_PATH = BASE_DIR / "results" / "lingjian_results.json"
SCORES_DIR = BASE_DIR / "scores"


def read_jsonl(path: Path) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Return mapping of file_path -> annotation, plus parse errors."""
    mapping: Dict[str, Dict[str, Any]] = {}
    errors: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                file_path = data.get("file_path")
                if file_path:
                    mapping[file_path] = data
            except json.JSONDecodeError as exc:
                errors.append({"line_number": line_no, "error": f"JSON decode error: {exc}", "raw_line": line})
    return mapping, errors


def read_results(path: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"结果文件不存在: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))

    prompts: List[str] = []
    results: List[Dict[str, Any]] = []

    if isinstance(data, dict):
        prompts = data.get("prompts") or []
        results = data.get("results") or []
    elif isinstance(data, list):
        results = data
    else:
        raise ValueError("结果文件格式不符合预期，应为列表或包含 results 字段的对象")

    if not prompts and results:
        for item in results:
            if isinstance(item, dict) and item.get("prompts"):
                prompts = item.get("prompts", [])
                break

    return results, prompts


def normalize(text: str) -> str:
    return text.lower()


def evaluate_keywords(keywords: List[str], response: str) -> Tuple[int, List[str], List[str]]:
    """Return score (1/0), hit keywords, miss keywords."""
    if not response:
        return 0, [], keywords
    resp_norm = normalize(response)
    hits: List[str] = []
    misses: List[str] = []
    for group in keywords:
        variants = [normalize(v.strip()) for v in group.split("|") if v.strip()]
        matched = any(variant in resp_norm for variant in variants)
        if matched:
            hits.append(group)
        else:
            misses.append(group)
    score = 1 if not misses else 0
    return score, hits, misses


def parse_groups(file_path: str) -> Tuple[str, str]:
    parts = Path(file_path).as_posix().split("/")
    year = parts[0] if parts else "unknown"
    category = parts[1] if len(parts) > 1 else "unknown"
    return year, category


def update_counter(counter: Dict[str, Dict[str, int]], key: str, score: int) -> None:
    if key not in counter:
        counter[key] = {"total": 0, "correct": 0}
    counter[key]["total"] += 1
    counter[key]["correct"] += score


def score_file(results_path: Path) -> Path:
    annotations, parse_errors = read_jsonl(ANNOTATIONS_PATH)
    results, prompts = read_results(results_path)
    result_map = {item.get("file_path"): item for item in results if "file_path" in item}

    details: List[Dict[str, Any]] = []
    missing_response = 0
    total_score = 0

    by_year: Dict[str, Dict[str, int]] = {}
    by_category: Dict[str, Dict[str, int]] = {}

    for file_path, ann in annotations.items():
        keywords = ann.get("keywords") or []
        res_item = result_map.get(file_path, {})
        response = res_item.get("response")
        item_prompts = res_item.get("prompts") or prompts
        score, hits, misses = evaluate_keywords(keywords, response or "")
        total_score += score
        if not response:
            missing_response += 1

        year, category = parse_groups(file_path)
        update_counter(by_year, year, score)
        update_counter(by_category, category, score)

        details.append(
            {
                "file_path": file_path,
                "year": year,
                "category": category,
                "keywords": keywords,
                "response_present": bool(response),
                "score": score,
                "hit_keywords": hits,
                "miss_keywords": misses,
                "response": response,
                "prompts": item_prompts,
            }
        )

    total = len(annotations)
    stats = {
        "total_samples": total,
        "total_score": total_score,
        "accuracy": total_score / total if total else 0.0,
        "missing_response": missing_response,
        "parse_error_annotations": len(parse_errors),
        "by_year": {
            year: {
                "total": data["total"],
                "correct": data["correct"],
                "accuracy": data["correct"] / data["total"] if data["total"] else 0.0,
            }
            for year, data in by_year.items()
        },
        "by_category": {
            cat: {
                "total": data["total"],
                "correct": data["correct"],
                "accuracy": data["correct"] / data["total"] if data["total"] else 0.0,
            }
            for cat, data in by_category.items()
        },
    }

    output_payload = {
        "scored_at": datetime.now().isoformat(),
        "results_path": str(results_path),
        "annotation_path": str(ANNOTATIONS_PATH),
        "prompts": prompts,
        "details": details,
        "stats": stats,
        "parse_errors": parse_errors,
    }

    output_path = SCORES_DIR / results_path.name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="评分识别结果并写入 scores 目录（文件名与输入结果一致）")
    parser.add_argument("--results-path", type=Path, default=DEFAULT_RESULTS_PATH, help="识别结果 JSON 路径")
    args = parser.parse_args()

    output_path = score_file(args.results_path)
    print(f"评分完成，写入 {output_path}")


if __name__ == "__main__":
    main()

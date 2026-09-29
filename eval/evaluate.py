#!/usr/bin/env python
"""Evaluate FAISS retrieval quality for the Zhejiang travel knowledge base.

The primary metric is Evidence Hit@k: a question succeeds only when the top-k
results contain the expected source file and enough labeled evidence terms.
This intentionally bypasses the LLM so retrieval errors are not hidden by the
generation step.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def load_environment() -> None:
    """Load local secrets without printing their values."""
    from dotenv import load_dotenv

    candidates = (
        PROJECT_ROOT / ".env",
        PROJECT_ROOT.parent / ".env",
    )
    for path in candidates:
        if path.exists():
            load_dotenv(path, override=False)


def configured_k() -> int:
    import yaml

    config_path = PROJECT_ROOT / "config" / "faiss.yml"
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return int(config.get("k", 3))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the FAISS retrieval evaluation suite."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=EVAL_DIR / "questions.jsonl",
        help="JSONL evaluation set. Defaults to eval/questions.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EVAL_DIR / "results",
        help="Directory for results.jsonl, results.csv and summary.json.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Number of retrieved chunks. Defaults to k in config/faiss.yml.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only run the first N cases, useful for quick smoke tests.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate the evaluation set without loading FAISS or calling APIs.",
    )
    return parser.parse_args()


def load_cases(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"评测集不存在：{path}")

    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip().lstrip("\ufeff")
            if not stripped:
                continue
            try:
                case = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path.name} 第 {line_number} 行不是合法 JSON：{exc}"
                ) from exc
            cases.append(case)

    validate_cases(cases)
    return cases


def validate_cases(cases: list[dict[str, Any]]) -> None:
    if not cases:
        raise ValueError("评测集不能为空")

    required = {
        "id",
        "category",
        "question",
        "expected_sources",
        "expected_terms",
        "min_term_matches",
    }
    seen_ids: set[str] = set()

    for index, case in enumerate(cases, start=1):
        missing = required - case.keys()
        if missing:
            raise ValueError(
                f"第 {index} 条评测数据缺少字段：{', '.join(sorted(missing))}"
            )
        if case["id"] in seen_ids:
            raise ValueError(f"重复的评测 id：{case['id']}")
        seen_ids.add(case["id"])

        if not str(case["question"]).strip():
            raise ValueError(f"{case['id']} 的 question 不能为空")
        if not isinstance(case["expected_sources"], list) or not case["expected_sources"]:
            raise ValueError(f"{case['id']} 的 expected_sources 必须是非空列表")
        if not isinstance(case["expected_terms"], list) or not case["expected_terms"]:
            raise ValueError(f"{case['id']} 的 expected_terms 必须是非空列表")

        min_matches = int(case["min_term_matches"])
        if min_matches < 1 or min_matches > len(case["expected_terms"]):
            raise ValueError(
                f"{case['id']} 的 min_term_matches 必须在 1 到 "
                f"{len(case['expected_terms'])} 之间"
            )


def normalize_source(source: Any) -> str:
    normalized = str(source or "").replace("\\", "/").rstrip("/")
    return normalized.rsplit("/", 1)[-1]


def evaluate_case(
    case: dict[str, Any],
    vector_store: Any,
    k: int,
) -> dict[str, Any]:
    expected_sources = {normalize_source(item) for item in case["expected_sources"]}
    expected_terms = [str(item) for item in case["expected_terms"]]
    min_matches = int(case["min_term_matches"])

    documents = vector_store.similarity_search(case["question"], k=k)
    retrieved: list[dict[str, Any]] = []
    source_hit = False
    matched_rank: int | None = None
    matched_terms: list[str] = []
    best_term_ratio = 0.0

    for rank, document in enumerate(documents, start=1):
        source = normalize_source(document.metadata.get("source"))
        content = document.page_content or ""
        terms = [term for term in expected_terms if term in content]
        source_match = source in expected_sources
        evidence_match = source_match and len(terms) >= min_matches

        source_hit = source_hit or source_match
        best_term_ratio = max(best_term_ratio, len(terms) / len(expected_terms))

        if evidence_match and matched_rank is None:
            matched_rank = rank
            matched_terms = terms

        retrieved.append(
            {
                "rank": rank,
                "source": source,
                "source_match": source_match,
                "matched_terms": terms,
                "content": content,
            }
        )

    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "expected_sources": sorted(expected_sources),
        "expected_terms": expected_terms,
        "min_term_matches": min_matches,
        "source_hit_at_k": source_hit,
        "evidence_hit_at_k": matched_rank is not None,
        "matched_rank": matched_rank,
        "matched_terms": matched_terms,
        "best_term_ratio": best_term_ratio,
        "retrieved": retrieved,
    }


def rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def summarize(
    results: list[dict[str, Any]],
    k: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    total = len(results)
    source_hits = sum(result["source_hit_at_k"] for result in results)
    evidence_hits = sum(result["evidence_hit_at_k"] for result in results)
    reciprocal_ranks = [
        1.0 / result["matched_rank"] if result["matched_rank"] else 0.0
        for result in results
    ]
    term_ratios = [float(result["best_term_ratio"]) for result in results]

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        grouped[str(result["category"])].append(result)

    by_category: dict[str, dict[str, Any]] = {}
    for category, items in sorted(grouped.items()):
        category_evidence_hits = sum(item["evidence_hit_at_k"] for item in items)
        by_category[category] = {
            "total": len(items),
            "evidence_hits": category_evidence_hits,
            "evidence_hit_rate_at_k": rate(category_evidence_hits, len(items)),
        }

    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sample_size": total,
        "k": k,
        "metric_definition": (
            "Evidence Hit@k：前 k 个检索片段中包含预期来源文档，且至少命中 "
            "min_term_matches 个标注证据词。该指标衡量检索证据命中率，不等同于"
            "最终回答准确率。"
        ),
        "metrics": {
            "evidence_hits": evidence_hits,
            "evidence_hit_rate_at_k": rate(evidence_hits, total),
            "source_hits": source_hits,
            "source_hit_rate_at_k": rate(source_hits, total),
            "mrr_at_k": sum(reciprocal_ranks) / total if total else 0.0,
            "average_best_term_ratio": (
                sum(term_ratios) / len(term_ratios) if term_ratios else 0.0
            ),
        },
        "by_category": by_category,
        "failed_case_ids": [
            result["id"] for result in results if not result["evidence_hit_at_k"]
        ],
        "elapsed_seconds": round(elapsed_seconds, 3),
    }


def write_results(
    output_dir: Path,
    results: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")

    fieldnames = [
        "id",
        "category",
        "question",
        "source_hit_at_k",
        "evidence_hit_at_k",
        "matched_rank",
        "matched_terms",
        "retrieved_sources",
        "top_1_preview",
    ]
    with (output_dir / "results.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            retrieved = result["retrieved"]
            writer.writerow(
                {
                    "id": result["id"],
                    "category": result["category"],
                    "question": result["question"],
                    "source_hit_at_k": result["source_hit_at_k"],
                    "evidence_hit_at_k": result["evidence_hit_at_k"],
                    "matched_rank": result["matched_rank"] or "",
                    "matched_terms": json.dumps(
                        result["matched_terms"], ensure_ascii=False
                    ),
                    "retrieved_sources": json.dumps(
                        [item["source"] for item in retrieved], ensure_ascii=False
                    ),
                    "top_1_preview": (
                        retrieved[0]["content"][:120].replace("\n", " ")
                        if retrieved
                        else ""
                    ),
                }
            )

    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
        file.write("\n")


def main() -> int:
    args = parse_args()
    cases = load_cases(args.questions)
    if args.limit is not None:
        cases = cases[: max(args.limit, 0)]

    k = args.k if args.k is not None else configured_k()
    if k < 1:
        raise ValueError("--k 必须大于 0")

    if args.check_only:
        print(f"评测集校验通过：{len(cases)} 条，k={k}")
        return 0

    load_environment()
    if not os.getenv("DASHSCOPE_API_KEY"):
        print(
            "未检测到 DASHSCOPE_API_KEY。请在项目 .env 或父目录 .env 中配置后再运行。",
            file=sys.stderr,
        )
        return 2

    from rag.vector_store import VectorStoreService

    vector_store = VectorStoreService()
    if vector_store.vector_store is None:
        print("FAISS 索引不存在，请先构建知识库索引。", file=sys.stderr)
        return 2

    started_at = time.perf_counter()
    results: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        result = evaluate_case(case, vector_store.vector_store, k)
        results.append(result)
        status = "HIT" if result["evidence_hit_at_k"] else "MISS"
        print(
            f"[{index:02d}/{len(cases):02d}] {status:4s} "
            f"{result['id']} {result['question']}"
        )

    elapsed_seconds = time.perf_counter() - started_at
    summary = summarize(results, k=k, elapsed_seconds=elapsed_seconds)
    write_results(args.output_dir, results, summary)

    metrics = summary["metrics"]
    print("\n评测结果")
    print(f"- Evidence Hit@{k}: {metrics['evidence_hit_rate_at_k']:.1%}")
    print(f"- Source Hit@{k}: {metrics['source_hit_rate_at_k']:.1%}")
    print(f"- MRR@{k}: {metrics['mrr_at_k']:.4f}")
    print(
        "- 平均证据词覆盖率: "
        f"{metrics['average_best_term_ratio']:.1%}"
    )
    print(f"- 失败用例: {', '.join(summary['failed_case_ids']) or '无'}")
    print(f"- 结果目录: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



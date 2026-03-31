"""
检索评测脚本（最小可用版）

功能：
1) 读取 eval/retrieval_eval_set.csv
2) 对每条 query 执行：
   - 检索命中评估（retrieval_hit）
   - 回答关键词命中评估（answer_keyword_hit）
3) 输出明细 CSV + 汇总指标

用法示例：
    .venv\\Scripts\\python eval/run_retrieval_eval.py
    .venv\\Scripts\\python eval/run_retrieval_eval.py --input eval/retrieval_eval_set.csv --out eval/retrieval_eval_results.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

# 允许从 eval/ 子目录脚本直接导入项目包（rag/, agent/, utils/ 等）
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.rag_service import RagSummarizeService


@dataclass
class EvalRecord:
    id: str
    category: str
    query: str
    expected_keywords: list[str]
    gold_sources: list[str]
    gold_answer_outline: str
    difficulty: str


def parse_expected_keywords(raw: str) -> list[str]:
    return [x.strip() for x in raw.split("|") if x.strip()]


def parse_gold_sources(raw: str) -> list[str]:
    return [x.strip() for x in raw.split("|") if x.strip()]


def load_eval_set(path: Path) -> list[EvalRecord]:
    rows: list[EvalRecord] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                EvalRecord(
                    id=str(row.get("id", "")).strip(),
                    category=str(row.get("category", "")).strip(),
                    query=str(row.get("query", "")).strip(),
                    expected_keywords=parse_expected_keywords(
                        str(row.get("expected_keywords", ""))
                    ),
                    gold_sources=parse_gold_sources(str(row.get("gold_source", ""))),
                    gold_answer_outline=str(row.get("gold_answer_outline", "")).strip(),
                    difficulty=str(row.get("difficulty", "")).strip(),
                )
            )
    return rows


def contains_any_keyword(text: str, keywords: Iterable[str]) -> bool:
    if not text:
        return False
    return any(k in text for k in keywords)


def keyword_coverage(text: str, keywords: list[str]) -> float:
    if not keywords:
        return 0.0
    hit = sum(1 for k in keywords if k in text)
    return hit / len(keywords)


def source_hit(retrieved_sources: list[str], gold_sources: list[str]) -> bool:
    if not gold_sources:
        return False
    for src in retrieved_sources:
        for g in gold_sources:
            if g and g in src:
                return True
    return False


FAULT_RULES = {
    "problem_judgement": ["可能原因", "可能是", "原因", "判断"],
    "priority_hint": ["优先", "第一步", "先", "再", "最后"],
    "steps": ["步骤", "检查", "清理", "重连", "复位", "排查"],
    "safety": ["断电", "注意", "请勿", "避免", "安全"],
}


def evaluate_fault_structure(answer: str, category: str) -> tuple[int, str]:
    """
    故障类结构化规则：
    - 问题判断
    - 优先级提示
    - 排查步骤
    - 安全提示
    四项全满足记 1，否则 0，并返回缺失项。
    """
    if category != "故障":
        return 1, ""

    missing: list[str] = []
    for part, keywords in FAULT_RULES.items():
        if not any(k in answer for k in keywords):
            missing.append(part)

    return (1, "" if not missing else "|".join(missing)) if not missing else (0, "|".join(missing))


def evaluate_one(rag: RagSummarizeService, rec: EvalRecord, candidate_k: int) -> dict:
    # 1) 检索候选（用于 retrieval_hit）
    docs = rag.vector_store.get_retriever(k=candidate_k).invoke(rec.query)
    retrieved_text = "\n".join(doc.page_content for doc in docs)
    retrieved_sources = []
    for doc in docs:
        meta = doc.metadata or {}
        retrieved_sources.append(str(meta.get("source", "")))

    # 检索命中口径改为“来源命中”（避免仅按字面关键词匹配导致大量假阴性）
    retrieval_hit = int(source_hit(retrieved_sources, rec.gold_sources))
    retrieval_keyword_coverage = keyword_coverage(retrieved_text, rec.expected_keywords)

    # 2) 最终回答（用于 answer_keyword_hit）
    answer = rag.rag_summarize(rec.query)
    answer_keyword_hit = int(contains_any_keyword(answer, rec.expected_keywords))
    answer_keyword_coverage = keyword_coverage(answer, rec.expected_keywords)
    fault_structure_pass, fault_missing_parts = evaluate_fault_structure(
        answer, rec.category
    )

    return {
        "id": rec.id,
        "category": rec.category,
        "difficulty": rec.difficulty,
        "query": rec.query,
        "expected_keywords": "|".join(rec.expected_keywords),
        "gold_source": "|".join(rec.gold_sources),
        "retrieved_sources": "|".join(sorted(set(s for s in retrieved_sources if s))),
        "retrieved_doc_count": len(docs),
        "retrieval_hit": retrieval_hit,
        "retrieval_keyword_coverage": f"{retrieval_keyword_coverage:.3f}",
        "answer_keyword_hit": answer_keyword_hit,
        "answer_keyword_coverage": f"{answer_keyword_coverage:.3f}",
        "fault_structure_pass": fault_structure_pass,
        "fault_missing_parts": fault_missing_parts,
        "gold_answer_outline": rec.gold_answer_outline,
        "answer": answer.replace("\n", " ").strip(),
    }


def summarize(results: list[dict]) -> dict:
    n = len(results) or 1
    retrieval_hit_rate = sum(int(r["retrieval_hit"]) for r in results) / n
    answer_hit_rate = sum(int(r["answer_keyword_hit"]) for r in results) / n
    retrieval_cov = sum(float(r["retrieval_keyword_coverage"]) for r in results) / n
    answer_cov = sum(float(r["answer_keyword_coverage"]) for r in results) / n
    fault_rows = [r for r in results if r.get("category") == "故障"]
    fault_n = len(fault_rows) or 1
    fault_structure_pass_rate = (
        sum(int(r.get("fault_structure_pass", 0)) for r in fault_rows) / fault_n
        if fault_rows
        else 1.0
    )
    return {
        "total": len(results),
        "retrieval_hit_rate": retrieval_hit_rate,
        "answer_keyword_hit_rate": answer_hit_rate,
        "retrieval_keyword_coverage_avg": retrieval_cov,
        "answer_keyword_coverage_avg": answer_cov,
        "fault_structure_pass_rate": fault_structure_pass_rate,
    }


def summarize_by_category(results: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = {}
    for r in results:
        grouped.setdefault(str(r["category"]), []).append(r)
    return {cat: summarize(rows) for cat, rows in grouped.items()}


def write_results(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def select_failure_topn(rows: list[dict], top_n: int) -> list[dict]:
    """
    失败样本排序规则：
    1) retrieval_hit=0 优先
    2) answer_keyword_coverage 越低越靠前
    """
    def sort_key(r: dict):
        retrieval_hit = int(r.get("retrieval_hit", 0))
        answer_cov = float(r.get("answer_keyword_coverage", 0.0))
        # retrieval_hit=0 的条目排前面；同组内 coverage 越低越靠前
        return (retrieval_hit, answer_cov)

    sorted_rows = sorted(rows, key=sort_key)
    return sorted_rows[: max(0, top_n)]


def main():
    parser = argparse.ArgumentParser(description="Run retrieval evaluation set.")
    parser.add_argument(
        "--input",
        default="eval/retrieval_eval_set.csv",
        help="Input eval CSV path.",
    )
    parser.add_argument(
        "--out",
        default="eval/retrieval_eval_results.csv",
        help="Output result CSV path.",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=12,
        help="Retriever candidate k used for retrieval_hit check.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="输出失败样本 TopN（优先 retrieval_hit=0，再按 answer_keyword_coverage 升序）。",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    eval_set = load_eval_set(input_path)
    rag = RagSummarizeService()

    # 预热检查：若向量库为空，尝试自动加载知识文件
    try:
        initial_count = rag.vector_store.vector_store._collection.count()
    except Exception:
        initial_count = -1
    if initial_count == 0:
        print("[warmup] vector store is empty, try loading documents ...")
        rag.vector_store.load_document()
        rag = RagSummarizeService()
        try:
            after_count = rag.vector_store.vector_store._collection.count()
        except Exception:
            after_count = -1
        print(f"[warmup] collection_count: {initial_count} -> {after_count}")

    results: list[dict] = []
    for idx, rec in enumerate(eval_set, start=1):
        print(f"[{idx}/{len(eval_set)}] evaluating: {rec.id} | {rec.query}")
        row = evaluate_one(rag, rec, candidate_k=args.candidate_k)
        results.append(row)

    write_results(out_path, results)

    overall = summarize(results)
    by_category = summarize_by_category(results)

    print("\n=== Overall ===")
    print(f"total: {overall['total']}")
    print(f"retrieval_hit_rate: {overall['retrieval_hit_rate']:.3f}")
    print(f"answer_keyword_hit_rate: {overall['answer_keyword_hit_rate']:.3f}")
    print(
        f"retrieval_keyword_coverage_avg: {overall['retrieval_keyword_coverage_avg']:.3f}"
    )
    print(f"answer_keyword_coverage_avg: {overall['answer_keyword_coverage_avg']:.3f}")
    print(f"fault_structure_pass_rate: {overall['fault_structure_pass_rate']:.3f}")

    print("\n=== By Category ===")
    for cat, m in by_category.items():
        print(
            f"{cat}: total={m['total']}, retrieval_hit_rate={m['retrieval_hit_rate']:.3f}, "
            f"answer_keyword_hit_rate={m['answer_keyword_hit_rate']:.3f}"
        )

    # 失败样本 TopN 输出
    topn_rows = select_failure_topn(results, args.top_n)
    topn_out = out_path.with_name(f"{out_path.stem}_topn.csv")
    write_results(topn_out, topn_rows)

    print(f"\n=== Failure Top{args.top_n} ===")
    for r in topn_rows:
        print(
            f"{r['id']} | retrieval_hit={r['retrieval_hit']} | "
            f"answer_cov={r['answer_keyword_coverage']} | query={r['query']}"
        )

    print(f"\nresults saved to: {out_path}")
    print(f"failure topN saved to: {topn_out}")


if __name__ == "__main__":
    main()


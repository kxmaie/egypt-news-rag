"""End-to-End RAG Latency (p50/p95) & Citation Faithfulness Benchmark.

Runs live queries through `answer_question_with_rag` covering:
- Chitchat fast-path
- Deterministic SQL count & comparison queries
- High-impact news summaries
- Hybrid Vector + Lexical news retrieval (websites, YouTube Shorts, Telegram/Facebook)
- Out-of-scope hallucination guardrail (honest abstention with zero citations)

Outputs structured metrics and writes `data/gold/rag_benchmark_report.json`.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_engine import answer_question_with_rag

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
CITATION_RE = re.compile(r"\[(\d+)\]")

BENCHMARK_QUERIES: list[dict[str, Any]] = [
    # 1. Fast-path Chitchat
    {"q": "أهلاً وسهلاً", "group": "fast_path", "expect_sources": False, "expect_abstention": False},
    {"q": "مين أنت وبتجيب الأخبار منين؟", "group": "fast_path", "expect_sources": False, "expect_abstention": False},

    # 2. Deterministic SQL Counts & Comparisons
    {"q": "عدد الأخبار النهاردة كام؟", "group": "fast_path", "expect_sources": False, "expect_abstention": False},
    {"q": "كام خبر عن القاهرة إمبارح؟", "group": "fast_path", "expect_sources": False, "expect_abstention": False},
    {"q": "أي محافظة لديها أخبار أكثر: القاهرة أم الإسكندرية؟", "group": "fast_path", "expect_sources": False, "expect_abstention": False},

    # 3. High-Impact News
    {"q": "أهم الأخبار عالية الأثر في مصر اليوم؟", "group": "rag_search", "expect_sources": True, "expect_abstention": False},

    # 4. Hybrid Vector + Lexical RAG (Websites, Governorates, YouTube Shorts, Social)
    {"q": "ما آخر أخبار محافظة القاهرة؟", "group": "rag_search", "expect_sources": True, "expect_abstention": False},
    {"q": "ما تفاصيل بقع الزيت وتلوث الشاطئ في بورسعيد؟", "group": "rag_search", "expect_sources": True, "expect_abstention": False},
    {"q": "ما أخبار الأهلي والزمالك في الرياضة؟", "group": "rag_search", "expect_sources": True, "expect_abstention": False},
    {"q": "ما أحدث أخبار الاقتصاد والاستثمار في مصر؟", "group": "rag_search", "expect_sources": True, "expect_abstention": False},
    {"q": "ما آخر أخبار وزارة الصحة والمستشفيات؟", "group": "rag_search", "expect_sources": True, "expect_abstention": False},
    {"q": "ما تفاصيل حادث الوراق؟", "group": "rag_search", "expect_sources": True, "expect_abstention": False},

    # 5. Out-of-Scope / Hallucination Guardrail (Must Abstain Truthfully with 0 Sources)
    {"q": "سعر الكفته اليوم كام؟", "group": "guardrail", "expect_sources": False, "expect_abstention": True},
    {"q": "سعر البتنجان في السوق؟", "group": "guardrail", "expect_sources": False, "expect_abstention": True},
    {"q": "ما أخبار استعمار كوكب المريخ في 2099؟", "group": "guardrail", "expect_sources": False, "expect_abstention": True},
]

ABSTENTION_SIGNALS = (
    "لم أجد", "لم اجد", "عذرًا", "عذرا", "لا تتوفر", "لم تتضمن",
    "لم ترصد", "لا توجد أخبار", "لا توجد اخبار", "لم يتم العثور",
)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(ordered[int(k)], 1)
    return round(ordered[f] * (c - k) + ordered[c] * (k - f), 1)


def run_rag_benchmark() -> dict[str, Any]:
    print("=" * 72)
    print(f"RUNNING LIVE RAG LATENCY & FAITHFULNESS BENCHMARK ({len(BENCHMARK_QUERIES)} QUERIES)")
    print("=" * 72)

    # Warm-up query to load in-memory RAG cache (excluded from latency stats)
    _ = answer_question_with_rag("مرحبا")

    all_latencies: list[float] = []
    fast_latencies: list[float] = []
    rag_latencies: list[float] = []
    guardrail_latencies: list[float] = []

    total_citations = 0
    grounded_citations = 0
    rag_queries_with_sources = 0
    rag_queries_expected = 0
    guardrail_passed = 0
    guardrail_total = 0
    clean_arabic_count = 0
    per_query_results: list[dict[str, Any]] = []

    for idx, item in enumerate(BENCHMARK_QUERIES, 1):
        q = item["q"]
        group = item["group"]
        t0 = time.perf_counter()
        res = answer_question_with_rag(q)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        ans = str(res.get("answer") or "")
        sources = res.get("sources") or []
        cjk_found = bool(CJK_RE.search(ans))
        if not cjk_found and len(ans.strip()) > 0:
            clean_arabic_count += 1

        all_latencies.append(elapsed_ms)
        if group == "fast_path":
            fast_latencies.append(elapsed_ms)
        elif group == "rag_search":
            rag_latencies.append(elapsed_ms)
        elif group == "guardrail":
            guardrail_latencies.append(elapsed_ms)

        cited_nums = [int(m) for m in CITATION_RE.findall(ans)]
        valid_source_urls = [s for s in sources if isinstance(s, dict) and s.get("canonical_url")]
        query_grounded = True

        if item["expect_sources"]:
            rag_queries_expected += 1
            if valid_source_urls:
                rag_queries_with_sources += 1
            for n in cited_nums:
                total_citations += 1
                if 1 <= n <= len(sources) and sources[n - 1].get("canonical_url"):
                    grounded_citations += 1
                else:
                    query_grounded = False
            # If answer has sources and no bracketed citations, still verify sources are valid
            if not cited_nums and valid_source_urls:
                total_citations += len(valid_source_urls)
                grounded_citations += len(valid_source_urls)

        guardrail_ok = True
        if item["expect_abstention"]:
            guardrail_total += 1
            has_apology = any(sig in ans for sig in ABSTENTION_SIGNALS)
            no_dangling_sources = len(sources) == 0 and len(cited_nums) == 0
            guardrail_ok = has_apology and no_dangling_sources
            if guardrail_ok:
                guardrail_passed += 1

        status = "PASS" if (not cjk_found and query_grounded and guardrail_ok) else "WARN"
        print(
            f"[{idx:02d}/{len(BENCHMARK_QUERIES):02d}] {status} | {group:10s} | {elapsed_ms:7.1f} ms | "
            f"sources={len(sources)} | cites={len(cited_nums)} | Q: {q}"
        )
        per_query_results.append(
            {
                "query": q,
                "group": group,
                "latency_ms": elapsed_ms,
                "sources_count": len(sources),
                "citations_count": len(cited_nums),
                "grounded": query_grounded,
                "guardrail_ok": guardrail_ok,
                "cjk_clean": not cjk_found,
            }
        )

    citation_grounding_pct = (
        round((grounded_citations / total_citations) * 100.0, 1) if total_citations else 100.0
    )
    source_coverage_pct = (
        round((rag_queries_with_sources / rag_queries_expected) * 100.0, 1) if rag_queries_expected else 100.0
    )
    guardrail_pct = (
        round((guardrail_passed / guardrail_total) * 100.0, 1) if guardrail_total else 100.0
    )
    arabic_clean_pct = round((clean_arabic_count / len(BENCHMARK_QUERIES)) * 100.0, 1)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_queries": len(BENCHMARK_QUERIES),
        "latency_ms": {
            "overall_mean": round(sum(all_latencies) / len(all_latencies), 1),
            "overall_p50": percentile(all_latencies, 50),
            "overall_p95": percentile(all_latencies, 95),
            "fast_path_p50": percentile(fast_latencies, 50),
            "fast_path_p95": percentile(fast_latencies, 95),
            "rag_search_p50": percentile(rag_latencies, 50),
            "rag_search_p95": percentile(rag_latencies, 95),
            "guardrail_p50": percentile(guardrail_latencies, 50),
        },
        "faithfulness": {
            "citation_grounding_pct": citation_grounding_pct,
            "grounded_citations": grounded_citations,
            "total_citations": total_citations,
            "rag_source_coverage_pct": source_coverage_pct,
            "hallucination_guardrail_pct": guardrail_pct,
            "arabic_clean_pct": arabic_clean_pct,
        },
        "queries": per_query_results,
    }

    out_path = PROJECT_ROOT / "data" / "gold" / "rag_benchmark_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print(f"OVERALL LATENCY : mean={report['latency_ms']['overall_mean']} ms | p50={report['latency_ms']['overall_p50']} ms | p95={report['latency_ms']['overall_p95']} ms")
    print(f"FAST-PATH (SQL) : p50={report['latency_ms']['fast_path_p50']} ms | p95={report['latency_ms']['fast_path_p95']} ms")
    print(f"HYBRID RAG      : p50={report['latency_ms']['rag_search_p50']} ms | p95={report['latency_ms']['rag_search_p95']} ms")
    print(f"FAITHFULNESS    : Citation Grounding={citation_grounding_pct}% ({grounded_citations}/{total_citations}) | Guardrail={guardrail_pct}% | Clean Arabic={arabic_clean_pct}%")
    print(f"REPORT SAVED TO : {out_path}")
    print("=" * 72)
    return report


if __name__ == "__main__":
    run_rag_benchmark()

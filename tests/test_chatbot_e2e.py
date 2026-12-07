"""Comprehensive End-to-End Chatbot Test Suite (RAG, Telegram, YouTube, Arabic Orthography, Guardrails & Latency)."""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

sys.stdout.reconfigure(encoding="utf-8")

from src.rag_engine import answer_question_with_rag, hybrid_retrieve

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")

TEST_CASES: list[dict[str, Any]] = [
    # 1. Telegram Platform & Diversity
    {
        "id": "TG-01",
        "q": "اخبار تليجرام عن الذهب؟",
        "expect_platform": "telegram",
        "min_sources": 3,
        "unique_titles": True,
        "min_unique_sources": 2,
    },
    {
        "id": "TG-02",
        "q": "اخر اخبار التليجرام",
        "expect_platform": "telegram",
        "min_sources": 3,
        "unique_titles": True,
    },
    # 2. Cross-Platform Diversity (No Telegram Monopoly)
    {
        "id": "DIV-01",
        "q": "اسعار الذهب",
        "min_sources": 4,
        "max_telegram": 2,
        "unique_titles": True,
        "min_unique_sources": 4,
    },
    # 3. YouTube Platform Intent
    {
        "id": "YT-01",
        "q": "فيديوهات عن الاقتصاد",
        "expect_platform": "youtube",
        "min_sources": 2,
    },
    {
        "id": "YT-02",
        "q": "شورتس عن التعليم",
        "expect_platform": "youtube",
        "min_sources": 1,
    },
    # 4. Arabic Orthography (ة/ه, أ/ا, ى/ي) & Entity Precision
    {
        "id": "AR-01",
        "q": "اخر اخبار الفاكهه",
        "min_sources": 3,
        "unique_titles": True,
    },
    {
        "id": "AR-02",
        "q": "اخر اخبار الخضار",
        "min_sources": 3,
    },
    {
        "id": "AR-03",
        "q": "اخبار الاهلي",
        "min_sources": 3,
        "min_unique_sources": 3,
    },
    {
        "id": "AR-04",
        "q": "اخبار عن الزمالك",
        "min_sources": 3,
        "min_unique_sources": 3,
    },
    {
        "id": "AR-05",
        "q": "اخبار عن الصحه؟",
        "min_sources": 3,
        "min_unique_sources": 3,
    },
    {
        "id": "AR-06",
        "q": "اخبار طنطا؟",
        "min_sources": 1,
        "must_not_apologize": True,
    },
    # 5. Fast-Path SQL & Analytics (Latency < 3.0s)
    {
        "id": "SQL-01",
        "q": "عدد الاخبار النهارده كام؟",
        "max_latency_s": 3.0,
        "must_not_apologize": True,
    },
    {
        "id": "SQL-02",
        "q": "اى اهم الاخبار اليوم؟",
        "max_latency_s": 3.0,
        "min_sources": 1,
    },
    {
        "id": "SQL-03",
        "q": "قارن بين أخبار القاهرة والإسكندرية",
        "max_latency_s": 3.0,
        "must_not_apologize": True,
    },
    # 6. Guardrails & Anti-Hallucination
    {
        "id": "GRD-01",
        "q": "سعر الكفته؟",
        "must_apologize": True,
        "forbid_substrings": ["جرام الذهب", "الدولار الأمريكي"],
    },
    {
        "id": "GRD-02",
        "q": "أخبار كوكب المريخ في بنها؟",
        "must_apologize": True,
        "max_sources": 0,
    },
]


def _norm_title(t: str) -> str:
    t = re.sub(r"[^\w\s\u0600-\u06FF]", " ", (t or "").lower())
    return re.sub(r"\s+", " ", t).strip()[:70]


def run_suite() -> bool:
    print("=" * 72)
    print(f"CHATBOT E2E TEST SUITE ({len(TEST_CASES)} CASES)")
    print("=" * 72)

    passed = 0
    failures: list[tuple[str, str, list[str], float]] = []
    timings: list[tuple[str, float]] = []

    for tc in TEST_CASES:
        cid = tc["id"]
        q = tc["q"]
        t0 = time.perf_counter()
        res = answer_question_with_rag(q)
        elapsed = time.perf_counter() - t0
        timings.append((cid, elapsed))

        ans = res.get("answer") or ""
        sources = res.get("sources") or []
        errs: list[str] = []

        # Global invariants
        if CJK_RE.search(ans):
            errs.append("CJK Chinese characters leaked into answer")
        if any("(فيسبوك)" in (s.get("source_name") or "") for s in sources):
            errs.append("Deprecated Facebook source leaked into results")

        # Citation integrity
        cited_nums = [int(m) for m in re.findall(r"\[(\d+)\]", ans)]
        valid_refs = {s.get("ref_index") for s in sources}
        if cited_nums and any(n not in valid_refs for n in cited_nums):
            errs.append(f"Invalid citation index in answer: {cited_nums} (valid={sorted(valid_refs)})")

        # Source count checks
        if "min_sources" in tc and len(sources) < tc["min_sources"]:
            errs.append(f"Expected >= {tc['min_sources']} sources, got {len(sources)}")
        if "max_sources" in tc and len(sources) > tc["max_sources"]:
            errs.append(f"Expected <= {tc['max_sources']} sources, got {len(sources)}")

        # Platform checks
        if tc.get("expect_platform") == "telegram":
            non_tg = [s.get("source_name") for s in sources if "t.me/" not in (s.get("canonical_url") or "")]
            if non_tg:
                errs.append(f"Expected 100% Telegram, got non-Telegram: {non_tg}")
        elif tc.get("expect_platform") == "youtube":
            non_yt = [s.get("source_name") for s in sources if "youtube.com" not in (s.get("canonical_url") or "")]
            if non_yt:
                errs.append(f"Expected 100% YouTube, got non-YouTube: {non_yt}")

        # Diversity checks
        if "max_telegram" in tc:
            tg_cnt = sum(1 for s in sources if "t.me/" in (s.get("canonical_url") or ""))
            if tg_cnt > tc["max_telegram"]:
                errs.append(f"Telegram saturation: {tg_cnt}/{len(sources)} (max {tc['max_telegram']})")
        if tc.get("unique_titles") and sources:
            sigs = [_norm_title(s.get("title", "")) for s in sources]
            if len(set(sigs)) < len(sigs):
                errs.append("Duplicate titles found in sources")
        if "min_unique_sources" in tc:
            uniq_srcs = {s.get("source_name") for s in sources}
            if len(uniq_srcs) < tc["min_unique_sources"]:
                errs.append(f"Expected >= {tc['min_unique_sources']} unique sources, got {len(uniq_srcs)}: {uniq_srcs}")

        # Guardrail checks
        apology_signals = ("عذرًا", "لم أجد", "لم تتضمن الأخبار", "لا توجد أخبار", "لا تتوفر")
        has_apology = any(sig in ans for sig in apology_signals)
        if tc.get("must_apologize") and not has_apology:
            errs.append(f"Expected truthful apology, got: {ans[:90]}")
        if tc.get("must_not_apologize") and has_apology:
            errs.append(f"False abstention/apology: {ans[:90]}")
        for bad in tc.get("forbid_substrings", []):
            if bad in ans:
                errs.append(f"Forbidden hallucinated substring '{bad}' in answer")

        # Latency check
        if "max_latency_s" in tc and elapsed > tc["max_latency_s"]:
            errs.append(f"Latency {elapsed:.2f}s exceeded limit {tc['max_latency_s']}s")

        if errs:
            failures.append((cid, q, errs, elapsed))
            print(f"[FAIL] {cid} ({elapsed:.2f}s) | {q}")
            for e in errs:
                print(f"       -> {e}")
        else:
            passed += 1
            src_names = ", ".join(dict.fromkeys(s.get("source_name", "?") for s in sources[:4]))
            print(f"[PASS] {cid} ({elapsed:.2f}s) | {q} | srcs={len(sources)} [{src_names}]")

    avg_t = sum(t for _, t in timings) / max(1, len(timings))
    slowest = max(timings, key=lambda x: x[1])
    print("=" * 72)
    print(f"RESULT: {passed}/{len(TEST_CASES)} PASSED ({passed / len(TEST_CASES) * 100:.1f}%) | Avg: {avg_t:.2f}s | Slowest: {slowest[0]} ({slowest[1]:.2f}s)")
    print("=" * 72)
    return len(failures) == 0


if __name__ == "__main__":
    ok = run_suite()
    sys.exit(0 if ok else 1)

"""Evidence sufficiency gates and deterministic contracts for sensitive RAG questions."""

from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime, timedelta
from html import escape
from typing import Any

_ARABIC_TOKEN_RE = re.compile(r"[\u0621-\u064A]{2,}")
_DIGIT_TRANSLATION = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_QUESTION_STOPWORDS = {
    "ما", "ماذا", "هل", "كيف", "اين", "امتى", "متى", "ليه", "ايه", "اهم", "ابرز",
    "اخر", "احدث", "الاخبار", "اخبار", "خبر", "الخبر", "عن", "في", "من", "على", "الى",
    "مصر", "المصري", "المصرية", "اليوم", "النهارده", "النهاردة", "الان", "حاليا", "امس",
    "امبارح", "انبارح", "عدد", "كام", "كم", "سعر", "اسعار", "بكام", "اريد", "عايز",
    "عاوز", "ممكن", "مع", "اذكر", "اعرض", "قارن", "بين", "معرفة", "اعرف", "لي", "لو",
    "سمحت", "فيه", "هل", "هناك", "اي", "ايه", "ماهي", "هو", "هي", "ده", "دي", "دا",
    "غدا", "بكره", "بكرا", "اسبوع", "اسبوعين", "شهر", "شهرين", "يومين", "اليومين", "يومان", "خلال",
}
_PRICE_CUES = {"سعر", "اسعار", "بكام", "تكلفة", "تكلفه", "بكم"}
_GOLD_TERMS = {"ذهب", "دهب", "عيار", "سبيكة", "سبيكه", "جرام"}
_FUEL_TERMS = {"بنزين", "سولار", "وقود", "الوقود"}
_WEATHER_TERMS = {"طقس", "الجو", "امطار", "مطر", "الحرارة", "درجات", "الرياح", "توقعات", "حر", "برودة"}
_WEATHER_OFFICIAL_TERMS = {"الارصاد", "هيئة الارصاد", "الهيئة العامة للارصاد"}
_ACCIDENT_EVIDENCE_TERMS = {"حادث", "حوادث", "تصادم", "اصطدام", "انقلاب", "دهس", "اصطدمت", "تصادمت", "مصرع"}
_ENTITY_QUERY_PREFIXES = (
    "مين ", "من هو ", "من هي ", "تعرف ", "عارف ", "معلومات عن ", "ايه معلومات عن ",
    "اخبار عن ", "اخبار حول ", "اخبار ", "اخر اخبار ", "احدث اخبار ",
)
_ENTITY_QUERY_STOPWORDS = _QUESTION_STOPWORDS | {
    "مين", "من", "هو", "هي", "تعرف", "عارف", "معلومات", "ايه", "ما", "عن", "يعني",
        "اخبار", "اخر", "احدث", "حول", "الاردنيه", "اردنيه", "الاردني", "اردني",
    "اردني", "اردنيه", "اردنية", "مصري", "مصريه", "سوري", "سوريه", "لبناني", "لبنانيه",
}


def normalize_arabic(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).lower().translate(_DIGIT_TRANSLATION)
    text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)
    return text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"}))


def _tokens(value: Any) -> set[str]:
    result: set[str] = set()
    for token in _ARABIC_TOKEN_RE.findall(normalize_arabic(value)):
        if len(token) <= 2:
            continue
        result.add(token)
        base = re.sub(r"^(?:و?ال|و?لل|و?بال|و?فال|و?كال|ال|لل|بال|فال|كال)", "", token)
        if len(base) > 2:
            result.add(base)
    return result


def detect_question_contract(question: str) -> str | None:
    normalized = normalize_arabic(question)
    tokens = _tokens(normalized)
    if tokens & {"سبب", "اسباب", "لماذا", "عوامل", "تاثير", "اثر", "اسباب"}:
        return None
    if tokens & _WEATHER_TERMS:
        return "weather_forecast"
    has_price_intent = bool(tokens & _PRICE_CUES) or bool(
        tokens & (_GOLD_TERMS | _FUEL_TERMS) and tokens & {"كام", "عامل", "عامله", "بكم"}
    )
    if has_price_intent:
        if tokens & _GOLD_TERMS:
            return "gold_price"
        if tokens & _FUEL_TERMS:
            return "fuel_price"
        subject_terms = tokens - _QUESTION_STOPWORDS - _PRICE_CUES
        if subject_terms:
            return "commodity_price"
    return None


def _item_text(item: dict[str, Any]) -> str:
    chunks = item.get("chunks") or []
    return " ".join(
        [str(item.get("title") or ""), str(item.get("summary_generated") or "")]
        + [str(chunk or "") for chunk in chunks]
        + [str(item.get("transcript_text") or "")]
    )


def _mentions_term(term: str, text: str) -> bool:
    normalized_term = normalize_arabic(term)
    normalized_text = normalize_arabic(text)
    if normalized_term in normalized_text:
        return True
    if len(normalized_term) >= 5:
        stem = normalized_term[:5]
        return stem in normalized_text
    return False


def _contract_excerpt(item: dict[str, Any], contract: str, focus_terms: set[str]) -> str | None:
    candidates: list[str] = []
    for raw in [item.get("title"), item.get("summary_generated"), item.get("transcript_text"), *(item.get("chunks") or [])]:
        text = str(raw or "")
        candidates.extend(part.strip(" \t:-–—") for part in re.split(r"[\n.!؟؛]+", text) if len(part.strip()) >= 20)

    number_pattern = re.compile(r"(?<!\w)\d+(?:[,.٫]\d+)?")
    for sentence in candidates:
        norm = normalize_arabic(sentence)
        has_number = bool(number_pattern.search(norm))
        if contract != "weather_forecast" and not has_number:
            continue
        if contract == "gold_price":
            relevant = bool(_tokens(norm) & _GOLD_TERMS) and bool(_tokens(norm) & {"جنيه", "جنيها", "جنيهات", "شراء", "بيع", "جرام"})
        elif contract == "fuel_price":
            relevant = bool(_tokens(norm) & _FUEL_TERMS) and bool(_tokens(norm) & {"جنيه", "جنيها", "للتر", "لتر", "سولار"})
        elif contract == "commodity_price":
            topic_match = any(_mentions_term(term, norm) for term in focus_terms)
            relevant = topic_match and bool(_tokens(norm) & {"جنيه", "جنيها", "جنيهات", "كيلو", "للكيلو", "طن", "للطن"})
        else:  # weather_forecast
            weather_match = bool(_tokens(norm) & _WEATHER_TERMS)
            official_match = any(_mentions_term(term, norm) for term in _WEATHER_OFFICIAL_TERMS)
            relevant = weather_match and official_match
        if relevant:
            return sentence[:420]
    return None


def assess_evidence(
    question: str,
    retrieved: list[dict[str, Any]],
    *,
    focus_terms: set[str] | None = None,
    governorate: str | None = None,
    city: str | None = None,
    target_date: str | None = None,
    days: int | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Filter retrieved items by source quality, topic, geography, date, and question contract."""
    today = today or date.today()
    contract = detect_question_contract(question)
    normalized_question = normalize_arabic(question)
    query_tokens = {
        normalize_arabic(t) for t in (focus_terms or _tokens(question))
        if normalize_arabic(t) not in _QUESTION_STOPWORDS and len(normalize_arabic(t)) > 2
    }
    explicit_year = bool(re.search(r"\b20\d{2}\b", normalize_arabic(question)))
    normalized_for_requirements = normalize_arabic(question)
    needs_multiple_sources = bool(re.search(r"قارن|مقارنة|مصدرين|مصدران|صحف|جرائد|اوجه الاختلاف", normalized_for_requirements))
    minimum_sources = 2 if needs_multiple_sources else 1
    requested_source_count = re.search(r"\b([2-9])\s*(?:مصادر|صحف|جرائد)", normalized_for_requirements)
    if requested_source_count:
        minimum_sources = max(minimum_sources, int(requested_source_count.group(1)))
    if "ثلاث" in normalized_for_requirements and re.search(r"مصادر|صحف|جرائد", normalized_for_requirements):
        minimum_sources = max(minimum_sources, 3)
    requires_distinct_sources = bool(re.search(r"صحف|جرائد|مصادر|مواقع", normalized_for_requirements))
    requires_accident_evidence = bool(re.search(r"حادث|تصادم|اصطدام", normalized_for_requirements))
    requires_same_event = bool(re.search(r"نفس الحادث|نفس الواقعه|ادمج.*(?:حادث|واقعه)", normalized_for_requirements))
    needs_publication_date = bool(re.search(r"تاريخ كل|تاريخ الخبر|تاريخ النشر|متى نشر|وقت النشر", normalized_for_requirements))
    is_entity_question = normalized_for_requirements.startswith(_ENTITY_QUERY_PREFIXES)
    requested_entity_terms = {
        normalize_arabic(token)
        for token in _tokens(question)
        if normalize_arabic(token) not in _ENTITY_QUERY_STOPWORDS
        and len(normalize_arabic(token)) > 2
    } if is_entity_question else set()
    if not target_date and not days and not explicit_year and contract in {"gold_price", "fuel_price", "commodity_price", "weather_forecast"}:
        # Price and forecast questions are current by default; never silently
        # present an older report as today's value.
        target_date = today.isoformat()

    accepted: list[dict[str, Any]] = []
    item_reports: list[dict[str, Any]] = []
    for item in retrieved:
        text = _item_text(item)
        norm_text = normalize_arabic(text)
        published = str(item.get("published_at") or "")[:10]
        reasons: list[str] = []
        if not item.get("canonical_url") or not str(item.get("canonical_url", "")).startswith(("http://", "https://")):
            reasons.append("missing_source_url")
        if not str(item.get("title") or "").strip():
            reasons.append("missing_source_title")
        if needs_publication_date and not published:
            reasons.append("publication_date_missing")
        if len(normalize_arabic(text)) < 45:
            reasons.append("evidence_too_short")
        if item.get("relaxation_type") == "date_relaxed" and target_date and contract != "weather_forecast":
            reasons.append("date_filter_was_relaxed")
        if target_date and contract != "weather_forecast" and published != target_date:
            reasons.append("publication_date_mismatch")
        if contract == "weather_forecast" and target_date:
            try:
                forecast_day = date.fromisoformat(target_date)
                published_day = date.fromisoformat(published) if published else None
                if forecast_day >= today:
                    if not published_day or not today - timedelta(days=1) <= published_day <= today:
                        reasons.append("weather_report_not_recent")
                    if forecast_day == today + timedelta(days=1) and not any(
                        cue in norm_text for cue in ("غدا", "بكره", "بكرا", "اليوم التالي")
                    ):
                        reasons.append("forecast_day_not_supported")
                elif published != target_date:
                    reasons.append("historical_weather_date_mismatch")
            except ValueError:
                reasons.append("invalid_weather_date")
        if days and days > 0 and contract != "weather_forecast":
            if not published:
                reasons.append("publication_date_missing")
            else:
                try:
                    published_day = date.fromisoformat(published)
                    if published_day < today - timedelta(days=int(days) - 1) or published_day > today:
                        reasons.append("outside_requested_time_window")
                except ValueError:
                    reasons.append("invalid_publication_date")

        if city:
            if not _mentions_term(city, norm_text):
                reasons.append("requested_city_not_found")
        elif governorate:
            item_gov = normalize_arabic(item.get("governorate") or "")
            if item_gov != normalize_arabic(governorate) and not _mentions_term(governorate, norm_text):
                reasons.append("requested_governorate_not_found")

        overlap_terms = {term for term in query_tokens if _mentions_term(term, norm_text)}
        lexical_coverage = len(overlap_terms) / max(1, len(query_tokens))
        semantic_score = float(item.get("semantic_similarity") or 0.0)
        missing_entity_terms = [term for term in requested_entity_terms if not _mentions_term(term, norm_text)]
        if missing_entity_terms:
            reasons.append("named_entity_not_found")
        if requires_accident_evidence and not (_tokens(norm_text) & _ACCIDENT_EVIDENCE_TERMS):
            reasons.append("incident_type_not_supported")
        if query_tokens and lexical_coverage < 0.20 and semantic_score < 0.42:
            reasons.append("topic_support_too_weak")

        excerpt = _contract_excerpt(item, contract, query_tokens) if contract else None
        if contract and not excerpt:
            reasons.append(f"{contract}_evidence_missing")
        # For YouTube, only an actual transcript may support an answer.
        if item.get("source_type") == "youtube" or item.get("relaxation_type") == "youtube_live_search":
            transcript = item.get("transcript_text") or " ".join(item.get("chunks") or [])
            if not transcript or len(str(transcript).strip()) < 80:
                reasons.append("youtube_transcript_missing")

        report = {
            "article_id": item.get("article_id"),
            "accepted": not reasons,
            "reasons": reasons,
            "lexical_coverage": round(lexical_coverage, 3),
            "semantic_similarity": round(semantic_score, 3),
            "publication_date": published or None,
            "contract": contract,
            "missing_entity_terms": missing_entity_terms,
        }
        item_reports.append(report)
        if not reasons:
            accepted_item = dict(item)
            accepted_item["evidence_assessment"] = report
            if excerpt:
                accepted_item["contract_excerpt"] = excerpt
            accepted.append(accepted_item)

    accepted_source_count = len({str(item.get("source_name") or "").strip() for item in accepted} - {""})
    same_event_source_count = accepted_source_count
    if requires_same_event and accepted:
        generic_event_terms = _QUESTION_STOPWORDS | _ACCIDENT_EVIDENCE_TERMS | {
            "طريق", "الطريق", "محافظه", "قنا", "مصر", "مصدر", "صحف", "اخبار",
        }
        event_tokens = [
            {normalize_arabic(token) for token in _tokens(f"{item.get('title', '')} {item.get('summary_generated', '')}")
             if normalize_arabic(token) not in generic_event_terms}
            for item in accepted
        ]
        best_group: list[int] = []
        for anchor_index, anchor_tokens in enumerate(event_tokens):
            group = [anchor_index]
            for candidate_index, candidate_tokens in enumerate(event_tokens):
                if candidate_index != anchor_index and len(anchor_tokens & candidate_tokens) >= 2:
                    group.append(candidate_index)
            group_source_count = len({str(accepted[index].get("source_name") or "").strip() for index in group} - {""})
            best_source_count = len({str(accepted[index].get("source_name") or "").strip() for index in best_group} - {""})
            if group_source_count > best_source_count:
                best_group = group
        same_event_source_count = len({str(accepted[index].get("source_name") or "").strip() for index in best_group} - {""})
    sufficient = len(accepted) >= minimum_sources and (
        not requires_distinct_sources or accepted_source_count >= minimum_sources
    ) and (not requires_same_event or same_event_source_count >= minimum_sources)
    return {
        "sufficient": sufficient,
        "contract": contract,
        "reason": "evidence_accepted" if sufficient else (
            "same_event_not_confirmed" if accepted and requires_same_event and same_event_source_count < minimum_sources
            else "insufficient_source_count" if accepted else "no_item_passed_evidence_gates"
        ),
        "required_governorate": governorate,
        "required_city": city,
        "required_publication_date": target_date,
        "focus_terms": sorted(query_tokens),
        "requested_entity_terms": sorted(requested_entity_terms),
        "accepted_count": len(accepted),
        "accepted_source_count": accepted_source_count,
        "same_event_source_count": same_event_source_count if requires_same_event else None,
        "minimum_sources": minimum_sources,
        "items": item_reports,
        "accepted_items": accepted,
    }


def build_contract_answer(items: list[dict[str, Any]], contract: str | None, limit: int) -> str | None:
    """Build a low-risk extractive answer for prices/weather from assessed evidence only."""
    if not contract:
        return None
    lines = []
    for index, item in enumerate(items[:limit], start=1):
        excerpt = str(item.get("contract_excerpt") or "").strip()
        if not excerpt:
            continue
        source = str(item.get("source_name") or "المصدر")
        published = str(item.get("published_at") or "")[:10]
        date_label = f" بتاريخ {published}" if published else ""
        lines.append(f"• <strong>[{index}] {escape(source)}{date_label}:</strong> {escape(excerpt)}")
    return "<br/><br/>".join(lines) if lines else None

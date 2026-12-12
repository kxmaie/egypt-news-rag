"""One-shot discovery from the configured Egyptian newspaper domains."""

from __future__ import annotations

import json
import logging
import re
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from src.rag_evidence_assessment import assess_evidence, normalize_arabic
from src.scraper import extract_full_article_details

logger = logging.getLogger("egypt_news_on_demand")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_CONFIG = PROJECT_ROOT / "config" / "sources.json"
SEARCH_TIMEOUT_SECONDS = 10
ARTICLE_TIMEOUT_SECONDS = 8


class _SearchResultParser(HTMLParser):
    """Read DuckDuckGo's HTML result anchors; article links are validated separately."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._active = False
        self._current: dict[str, str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key: value or "" for key, value in attrs if key}
        classes = set(values.get("class", "").split())
        if tag.lower() == "a" and "result__a" in classes:
            self._current = {"url": values.get("href", ""), "title": ""}
            self._active = True

    def handle_data(self, data: str) -> None:
        if self._active and self._current is not None:
            self._current["title"] += data

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._active and self._current is not None:
            self._current["title"] = re.sub(r"\s+", " ", self._current["title"]).strip()
            self.results.append(self._current)
            self._current = None
            self._active = False


def _configured_domains() -> dict[str, str]:
    try:
        config = json.loads(SOURCE_CONFIG.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not read configured publisher domains: %s", exc)
        return {}
    domains: dict[str, str] = {}
    for source in config.get("sources", []):
        if not source.get("enabled", True):
            continue
        parsed = urllib.parse.urlparse(str(source.get("url") or ""))
        host = parsed.hostname.lower().removeprefix("www.") if parsed.hostname else ""
        if host:
            domains[host] = str(source.get("source_name") or host)
    return domains


def _unwrap_result_url(raw_url: str) -> str:
    absolute = urllib.parse.urljoin("https://duckduckgo.com", raw_url)
    parsed = urllib.parse.urlparse(absolute)
    if parsed.hostname and parsed.hostname.endswith("duckduckgo.com"):
        target = urllib.parse.parse_qs(parsed.query).get("uddg", [""])[0]
        return urllib.parse.unquote(target)
    return absolute


def _is_configured_publisher_url(url: str, domains: dict[str, str]) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").lower().removeprefix("www.")
        return parsed.scheme == "https" and any(host == domain or host.endswith("." + domain) for domain in domains)
    except Exception:
        return False


def _query_focus_terms(question: str) -> set[str]:
    normalized = normalize_arabic(question)
    words = re.findall(r"[\u0621-\u064A]{3,}", normalized)
    stop = {
        "اخبار", "خبر", "اخر", "احدث", "اليوم", "النهارده", "امبارح", "امس", "عن", "في", "من",
        "هل", "ما", "ماذا", "ايه", "مين", "هو", "هي", "تعرف", "عارف", "معلومات", "عايز", "عاوز",
        "هات", "اذكر", "اعرض", "قارن", "بين", "خلال", "يوم", "ايام", "مصدر", "مصادر",
    }
    return {word.removeprefix("ال") for word in words if word not in stop and len(word.removeprefix("ال")) > 2}


def search_configured_publishers(question: str, limit: int = 5) -> list[dict[str, Any]]:
    """Search the configured newspaper sites, fetch original pages, and reject weak evidence."""
    domains = _configured_domains()
    if not domains or not question.strip():
        return []
    site_filter = " OR ".join(f"site:{domain}" for domain in domains)
    focus_phrase = " ".join(sorted(_query_focus_terms(question))) or question.strip()
    search_text = f"{focus_phrase} ({site_filter})"
    search_url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": search_text})
    request = urllib.request.Request(
        search_url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
            "Accept-Language": "ar-EG,ar;q=0.9,en;q=0.7",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=SEARCH_TIMEOUT_SECONDS) as response:
            page = response.read().decode("utf-8", errors="replace")
    except Exception as exc:
        logger.info("On-demand newspaper discovery unavailable: %s", exc)
        return []

    parser = _SearchResultParser()
    parser.feed(page)
    focus_terms = _query_focus_terms(question)
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    max_pages_to_fetch = max(4, min(6, limit + 1))
    for result in parser.results:
        url = _unwrap_result_url(result.get("url", ""))
        if not _is_configured_publisher_url(url, domains) or url in seen:
            continue
        seen.add(url)
        try:
            details = extract_full_article_details(url, timeout=ARTICLE_TIMEOUT_SECONDS)
        except Exception as exc:
            logger.debug("Could not extract discovered publisher article: %s", exc)
            continue
        title = str(details.get("title") or result.get("title") or "").strip()
        body = str(details.get("article_text") or details.get("summary") or "").strip()
        if not title or len(body) < 45:
            continue
        host = (urllib.parse.urlparse(url).hostname or "").lower().removeprefix("www.")
        item = {
            "article_id": -(50000 + len(candidates)),
            "title": title,
            "summary_generated": body[:1800],
            "source_name": domains.get(host) or next((name for domain, name in domains.items() if host.endswith("." + domain)), host),
            "category": details.get("category") or "أخبار عامة",
            "tone": "غير محدد",
            "governorate": None,
            "published_at": details.get("published_at") or None,
            "canonical_url": url,
            "score": 0.0,
            "chunks": [body[:5000]],
            "source_type": "newspaper",
            "evidence_type": "publisher_article",
        }
        gate = assess_evidence(question, [item], focus_terms=focus_terms)
        if gate["accepted_items"]:
            item["lexical_similarity"] = gate["items"][0]["lexical_coverage"]
            candidates.append(item)
        if len(candidates) >= max(1, min(5, limit)):
            break
        if len(seen) >= max_pages_to_fetch:
            break
    return candidates

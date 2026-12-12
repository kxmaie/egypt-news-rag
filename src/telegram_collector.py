"""Telegram news collector with Qwen analysis and PostgreSQL RAG indexing."""

from __future__ import annotations

import html as html_lib
import json
import logging
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import psycopg2

from src.db_loader import (
    _replace_country_impacts,
    _replace_entities,
    _replace_issues,
    _upsert_article,
    _upsert_event,
    get_db_config,
)
from src.llm_analyzer import (
    _normalize_arabic_for_match,
    analyze_single_article,
)
from src.rag_engine import (
    _detect_all_governorates_from_text,
    _detect_category_from_text,
)

logger = logging.getLogger("telegram_collector")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

TELEGRAM_CONFIG_PATH = PROJECT_ROOT / "config" / "telegram_sources.json"

_TG_BLOCK_RE = re.compile(
    r'data-post="([^"]+)"(.*?)class="tgme_widget_message_footer',
    re.S,
)
_TG_TEXT_RE = re.compile(r'class="tgme_widget_message_text[^"]*"[^>]*>(.*?)</div>', re.S)
_TG_TIME_RE = re.compile(r'<time[^>]+datetime="([^"]+)"', re.S)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+")


def load_telegram_sources_config() -> dict[str, Any]:
    """Load configured Telegram channels."""
    if TELEGRAM_CONFIG_PATH.exists():
        with open(TELEGRAM_CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"telegram_channels": []}


def _clean_telegram_text(raw: str) -> str:
    """Strip HTML tags, normalize whitespace, and remove trailing promo clutter."""
    if not raw:
        return ""
    text = raw.replace("<br/>", "\n").replace("<br>", "\n").replace("<br />", "\n")
    text = html_lib.unescape(_HTML_TAG_RE.sub(" ", text))
    text = _URL_RE.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def fetch_telegram_channel_posts(handle: str, limit: int = 5) -> list[dict[str, Any]]:
    """Fetch latest public messages from a Telegram channel via t.me/s/<handle>."""
    url = f"https://t.me/s/{handle}"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    posts: list[dict[str, Any]] = []
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            page = resp.read().decode("utf-8", errors="ignore")

        blocks = _TG_BLOCK_RE.findall(page)
        # Iterate from newest to oldest
        for data_post, body_html in reversed(blocks):
            if len(posts) >= limit:
                break
            text_m = _TG_TEXT_RE.search(body_html)
            if not text_m:
                continue
            clean_text = _clean_telegram_text(text_m.group(1))
            if len(clean_text) < 30:
                continue

            # Extract published timestamp
            pub_dt = datetime.now(timezone.utc)
            time_m = _TG_TIME_RE.search(body_html)
            if time_m:
                try:
                    pub_dt = datetime.fromisoformat(time_m.group(1).replace("Z", "+00:00"))
                except ValueError:
                    pass

            first_line = clean_text.splitlines()[0].strip()
            title = first_line[:130] if len(first_line) > 15 else clean_text[:130]
            canonical_url = f"https://t.me/{data_post}"
            posts.append(
                {
                    "canonical_url": canonical_url,
                    "title": title,
                    "content_text": clean_text,
                    "published_at": pub_dt,
                    "platform": "telegram",
                }
            )
    except Exception as exc:
        logger.warning(f"Failed fetching Telegram @{handle}: {exc}")
    return posts


def process_and_ingest_telegram_post(
    conn: psycopg2.extensions.connection,
    post: dict[str, Any],
    source_name: str,
    use_llm_analysis: bool = True,
) -> bool:
    """Analyze a Telegram post with Qwen, store it in Gold, and compute its embedding."""
    canonical_url = post["canonical_url"]
    title = (post.get("title") or "").strip()
    content_text = (post.get("content_text") or title).strip()
    pub_at = post.get("published_at") or datetime.now(timezone.utc)

    with conn.cursor() as cur:
        cur.execute("SELECT id FROM analyzed_articles WHERE canonical_url = %s;", (canonical_url,))
        if cur.fetchone():
            return False  # Already ingested

    combined = f"{title}\n{content_text}"
    norm_combined = _normalize_arabic_for_match(combined)
    govs = _detect_all_governorates_from_text(norm_combined)
    gov = govs[0] if govs else None
    cat = _detect_category_from_text(norm_combined) or "أخبار عامة"
    tone = "خبري موضوعي"
    if any(w in combined for w in ("عاجل", "حريق", "حادث", "مصرع", "انفجار", "انهيار", "غرق", "أزمة")):
        tone = "سلبي"
    elif any(w in combined for w in ("إنجاز", "افتتاح", "فوز", "نجاح", "اتفاق", "تطوير")):
        tone = "إيجابي"
    summary = content_text[:320] if len(content_text) > 40 else title

    gold_article: dict[str, Any] = {
        "canonical_url": canonical_url,
        "source_name": source_name,
        "title": title,
        "published_at": pub_at,
        "category": cat,
        "tone": tone,
        "summary_generated": summary,
        "analysis_status": "completed",
        "entities": [],
        "country_impacts": [],
        "event": None,
        "issues": [],
    }

    if use_llm_analysis and len(content_text) >= 25:
        try:
            analyzed = analyze_single_article(
                {
                    "canonical_url": canonical_url,
                    "source_name": source_name,
                    "title": title,
                    "published_at": pub_at.isoformat() if isinstance(pub_at, datetime) else str(pub_at),
                    "article_text": content_text,
                }
            )
            gold_article.update(analyzed)
            gold_article["published_at"] = pub_at
            cat = gold_article.get("category") or cat
            tone = gold_article.get("tone") or tone
            summary = gold_article.get("summary_generated") or summary
            if not gov:
                ev = gold_article.get("event") or {}
                for loc in ev.get("locations") or []:
                    if isinstance(loc, dict) and loc.get("governorate"):
                        gov = loc["governorate"]
                        break
        except Exception as llm_exc:
            logger.warning(f"LLM analysis failed for Telegram post {canonical_url}, using fallback: {llm_exc}")

    with conn.cursor() as cur:
        article_id = _upsert_article(cur, gold_article)
        if gold_article.get("entities"):
            _replace_entities(cur, article_id, gold_article["entities"])
        if gold_article.get("country_impacts"):
            _replace_country_impacts(cur, article_id, gold_article["country_impacts"])
        if gold_article.get("event"):
            _upsert_event(cur, article_id, gold_article["event"])
        if gold_article.get("issues"):
            _replace_issues(cur, article_id, gold_article["issues"])

        entity_names = [e.get("name", "") for e in (gold_article.get("entities") or []) if e.get("name")]
        entities_line = f"الكيانات: {'، '.join(entity_names[:8])}\n" if entity_names else ""
        chunk_text = (
            f"العنوان: {title}\n"
            f"المصدر: {source_name}\n"
            f"القسم: {cat}\n"
            f"المحافظة: {gov or 'عام'}\n"
            f"{entities_line}"
            f"الملخص: {summary}\n"
            f"النص:\n{content_text[:700]}"
        )

        vec = None
        try:
            from src.rag_engine import embed_texts_ollama

            vecs = embed_texts_ollama([chunk_text])
            if vecs:
                vec = vecs[0]
        except Exception as embed_err:
            logger.warning(f"Embedding failed for Telegram post {canonical_url}: {embed_err}")

        cur.execute(
            """
            INSERT INTO article_chunks (
                article_id,
                chunk_index,
                chunk_type,
                chunk_text,
                category,
                governorate,
                source_name,
                published_at,
                embedding
            )
            VALUES (%s, 0, 'overview', %s, %s, %s, %s, %s, %s)
            ON CONFLICT (article_id, chunk_index) DO UPDATE SET
                chunk_text = EXCLUDED.chunk_text,
                category = EXCLUDED.category,
                governorate = EXCLUDED.governorate,
                embedding = COALESCE(EXCLUDED.embedding, article_chunks.embedding),
                updated_at = NOW();
            """,
            (article_id, chunk_text, cat, gov, source_name, pub_at, vec),
        )

    conn.commit()
    logger.info(
        f"Ingested Telegram: [{source_name}] {title[:55]}... "
        f"(Gov: {gov}, Cat: {cat}, Entities: {len(gold_article.get('entities') or [])})"
    )
    return True


def run_telegram_news_pipeline(
    limit_per_source: int = 3,
    use_llm_analysis: bool = True,
) -> dict[str, Any]:
    """Collect configured public Telegram posts and ingest them into Gold/RAG."""
    config = load_telegram_sources_config()
    stats: dict[str, Any] = {"telegram_fetched": 0, "telegram_ingested": 0}

    with psycopg2.connect(**get_db_config()) as conn:
        for channel in config.get("telegram_channels") or []:
            name = channel["source_name"]
            handle = channel["handle"]
            logger.info("Fetching Telegram channel @%s (%s)...", handle, name)
            posts = fetch_telegram_channel_posts(handle, limit=limit_per_source)
            stats["telegram_fetched"] += len(posts)
            for post in posts:
                try:
                    if process_and_ingest_telegram_post(
                        conn, post, source_name=name, use_llm_analysis=use_llm_analysis
                    ):
                        stats["telegram_ingested"] += 1
                except Exception as exc:
                    conn.rollback()
                    logger.error("Failed ingesting Telegram post %s: %s", post.get("canonical_url"), exc)

    try:
        from src.rag_engine import _GLOBAL_RAG_CACHE
        _GLOBAL_RAG_CACHE.clear()
    except Exception:
        pass

    stats["total_fetched"] = stats["telegram_fetched"]
    stats["total_ingested"] = stats["telegram_ingested"]
    logger.info("Finished Telegram News Pipeline: %s", stats)
    return stats


if __name__ == "__main__":
    print(run_telegram_news_pipeline(limit_per_source=2))

"""Social Media News Collector (Telegram, Reddit, Google News / Custom Social RSS).

Fetches breaking news from public Egyptian/Arabic Telegram channels (t.me/s/),
Reddit Egypt communities (via official OAuth API when configured or RSS fallback),
and Google News Egypt / custom social RSS feeds (e.g. RSS.app / RSSHub for X & Facebook).
Runs full Gold LLM analysis (Qwen) and Ollama dense embeddings into PostgreSQL.
"""

from __future__ import annotations

import base64
import html as html_lib
import json
import logging
import os
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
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

logger = logging.getLogger("social_collector")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

SOCIAL_CONFIG_PATH = PROJECT_ROOT / "config" / "social_sources.json"

_TG_BLOCK_RE = re.compile(
    r'data-post="([^"]+)"(.*?)class="tgme_widget_message_footer',
    re.S,
)
_TG_TEXT_RE = re.compile(r'class="tgme_widget_message_text[^"]*"[^>]*>(.*?)</div>', re.S)
_TG_TIME_RE = re.compile(r'<time[^>]+datetime="([^"]+)"', re.S)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+")


def load_social_sources_config() -> dict[str, Any]:
    """Load configured Telegram, Reddit, and Social RSS sources."""
    if SOCIAL_CONFIG_PATH.exists():
        with open(SOCIAL_CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"telegram_channels": [], "reddit_subreddits": [], "rss_feeds": []}


def _clean_social_text(raw: str) -> str:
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
            clean_text = _clean_social_text(text_m.group(1))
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


def _get_reddit_oauth_token() -> str | None:
    """Obtain an app-only OAuth bearer token when REDDIT_CLIENT_ID & REDDIT_CLIENT_SECRET are set."""
    client_id = os.environ.get("REDDIT_CLIENT_ID", "").strip()
    client_secret = os.environ.get("REDDIT_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        return None
    try:
        creds = base64.b64encode(f"{client_id}:{client_secret}".encode("utf-8")).decode("ascii")
        data = urllib.parse.urlencode({"grant_type": "client_credentials"}).encode("utf-8")
        req = urllib.request.Request(
            "https://www.reddit.com/api/v1/access_token",
            data=data,
            headers={
                "Authorization": f"Basic {creds}",
                "User-Agent": "python:egypt-news-rag:v1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return payload.get("access_token")
    except Exception as exc:
        logger.warning(f"Reddit OAuth token request failed: {exc}")
        return None


def fetch_reddit_subreddit_posts(subreddit: str, limit: int = 5) -> list[dict[str, Any]]:
    """Fetch latest posts from a Reddit community (OAuth API if configured, else public RSS)."""
    posts: list[dict[str, Any]] = []
    ua = "python:egypt-news-rag:v1.0"

    token = _get_reddit_oauth_token()
    if token:
        try:
            url = f"https://oauth.reddit.com/r/{subreddit}/hot?limit={limit + 3}"
            req = urllib.request.Request(
                url,
                headers={"Authorization": f"Bearer {token}", "User-Agent": ua},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for child in (data.get("data") or {}).get("children") or []:
                if len(posts) >= limit:
                    break
                d = child.get("data") or {}
                if d.get("stickied"):
                    continue
                title = (d.get("title") or "").strip()
                selftext = _clean_social_text(d.get("selftext") or "")
                permalink = d.get("permalink") or ""
                if not title or not permalink:
                    continue
                created_utc = d.get("created_utc")
                pub_dt = (
                    datetime.fromtimestamp(float(created_utc), tz=timezone.utc)
                    if created_utc
                    else datetime.now(timezone.utc)
                )
                content = f"{title}\n{selftext}".strip() if selftext else title
                posts.append(
                    {
                        "canonical_url": f"https://www.reddit.com{permalink}",
                        "title": title[:160],
                        "content_text": content[:2000],
                        "published_at": pub_dt,
                        "platform": "reddit",
                    }
                )
            return posts
        except Exception as exc:
            logger.warning(f"Reddit OAuth fetch failed for r/{subreddit}: {exc}")

    # Fallback: official public Atom RSS feed (respects 429/403 cleanly)
    rss_url = f"https://www.reddit.com/r/{subreddit}/new/.rss"
    try:
        req = urllib.request.Request(rss_url, headers={"User-Agent": ua})
        with urllib.request.urlopen(req, timeout=12) as resp:
            xml_body = resp.read().decode("utf-8", errors="ignore")
        root = ET.fromstring(xml_body)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        for entry in root.findall("a:entry", ns):
            if len(posts) >= limit:
                break
            title_el = entry.find("a:title", ns)
            link_el = entry.find("a:link", ns)
            content_el = entry.find("a:content", ns)
            updated_el = entry.find("a:updated", ns)
            title = (title_el.text or "").strip() if title_el is not None else ""
            href = link_el.attrib.get("href", "").strip() if link_el is not None else ""
            if not title or not href:
                continue
            body_text = _clean_social_text(content_el.text or "") if content_el is not None else ""
            pub_dt = datetime.now(timezone.utc)
            if updated_el is not None and updated_el.text:
                try:
                    pub_dt = datetime.fromisoformat(updated_el.text.replace("Z", "+00:00"))
                except ValueError:
                    pass
            posts.append(
                {
                    "canonical_url": href,
                    "title": title[:160],
                    "content_text": f"{title}\n{body_text}".strip()[:2000],
                    "published_at": pub_dt,
                    "platform": "reddit",
                }
            )
    except Exception as exc:
        logger.info(
            f"Reddit r/{subreddit} RSS unavailable ({exc}); set REDDIT_CLIENT_ID & REDDIT_CLIENT_SECRET in .env for OAuth API."
        )
    return posts


def fetch_rss_feed_posts(url: str, platform: str = "google_news", limit: int = 5) -> list[dict[str, Any]]:
    """Fetch latest posts from Google News Egypt RSS or custom social RSS (Facebook/X via RSS.app/RSSHub)."""
    posts: list[dict[str, Any]] = []
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            xml_body = resp.read()
        root = ET.fromstring(xml_body)
        for item in root.findall(".//item"):
            if len(posts) >= limit:
                break
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            desc = _clean_social_text(item.findtext("description") or "")
            pub_raw = (item.findtext("pubDate") or "").strip()
            if not title or not link:
                continue
            pub_dt = datetime.now(timezone.utc)
            if pub_raw:
                try:
                    pub_dt = parsedate_to_datetime(pub_raw)
                    if pub_dt.tzinfo is None:
                        pub_dt = pub_dt.replace(tzinfo=timezone.utc)
                except Exception:
                    pass
            content = f"{title}\n{desc}".strip() if desc and desc != title else title
            posts.append(
                {
                    "canonical_url": link,
                    "title": title[:180],
                    "content_text": content[:2000],
                    "published_at": pub_dt,
                    "platform": platform,
                }
            )
    except Exception as exc:
        logger.warning(f"Failed fetching RSS {url}: {exc}")
    return posts


def process_and_ingest_social_post(
    conn: psycopg2.extensions.connection,
    post: dict[str, Any],
    source_name: str,
    use_llm_analysis: bool = True,
) -> bool:
    """Analyze a social post with Qwen Gold LLM, store in Postgres, and compute Ollama embedding."""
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
            logger.warning(f"LLM analysis failed for social post {canonical_url}, using fallback: {llm_exc}")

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
            logger.warning(f"Embedding failed for social post {canonical_url}: {embed_err}")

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
        f"Ingested Social [{post.get('platform')}]: [{source_name}] {title[:55]}... "
        f"(Gov: {gov}, Cat: {cat}, Entities: {len(gold_article.get('entities') or [])})"
    )
    return True


def run_social_news_pipeline(
    limit_per_source: int = 3,
    use_llm_analysis: bool = True,
    platforms: list[str] | None = None,
) -> dict[str, Any]:
    """Run ingestion across Telegram, Reddit, and Social/Google News RSS feeds."""
    cfg_sources = load_social_sources_config()
    allowed = set(platforms) if platforms else {"telegram", "reddit", "google_news", "rss"}

    stats: dict[str, Any] = {
        "telegram_fetched": 0,
        "telegram_ingested": 0,
        "reddit_fetched": 0,
        "reddit_ingested": 0,
        "rss_fetched": 0,
        "rss_ingested": 0,
    }

    db_cfg = get_db_config()
    with psycopg2.connect(**db_cfg) as conn:
        if "telegram" in allowed:
            for ch in cfg_sources.get("telegram_channels") or []:
                name = ch["source_name"]
                handle = ch["handle"]
                logger.info(f"Fetching Telegram channel @{handle} ({name})...")
                posts = fetch_telegram_channel_posts(handle, limit=limit_per_source)
                stats["telegram_fetched"] += len(posts)
                for p in posts:
                    try:
                        if process_and_ingest_social_post(conn, p, source_name=name, use_llm_analysis=use_llm_analysis):
                            stats["telegram_ingested"] += 1
                    except Exception as exc:
                        conn.rollback()
                        logger.error(f"Failed ingesting Telegram post {p.get('canonical_url')}: {exc}")

        if "reddit" in allowed:
            for sub in cfg_sources.get("reddit_subreddits") or []:
                name = sub["source_name"]
                subreddit = sub["subreddit"]
                logger.info(f"Fetching Reddit r/{subreddit} ({name})...")
                posts = fetch_reddit_subreddit_posts(subreddit, limit=limit_per_source)
                stats["reddit_fetched"] += len(posts)
                for p in posts:
                    try:
                        if process_and_ingest_social_post(conn, p, source_name=name, use_llm_analysis=use_llm_analysis):
                            stats["reddit_ingested"] += 1
                    except Exception as exc:
                        conn.rollback()
                        logger.error(f"Failed ingesting Reddit post {p.get('canonical_url')}: {exc}")

        if "google_news" in allowed or "rss" in allowed:
            for feed in cfg_sources.get("rss_feeds") or []:
                name = feed["source_name"]
                url = feed["url"]
                plat = feed.get("platform", "rss")
                logger.info(f"Fetching Social/Aggregator RSS ({name})...")
                posts = fetch_rss_feed_posts(url, platform=plat, limit=limit_per_source)
                stats["rss_fetched"] += len(posts)
                for p in posts:
                    try:
                        if process_and_ingest_social_post(conn, p, source_name=name, use_llm_analysis=use_llm_analysis):
                            stats["rss_ingested"] += 1
                    except Exception as exc:
                        conn.rollback()
                        logger.error(f"Failed ingesting RSS post {p.get('canonical_url')}: {exc}")

    try:
        from src.rag_engine import _GLOBAL_RAG_CACHE

        _GLOBAL_RAG_CACHE.clear()
    except Exception:
        pass

    stats["total_fetched"] = stats["telegram_fetched"] + stats["reddit_fetched"] + stats["rss_fetched"]
    stats["total_ingested"] = stats["telegram_ingested"] + stats["reddit_ingested"] + stats["rss_ingested"]
    logger.info(f"Finished Social News Pipeline: {stats}")
    return stats


if __name__ == "__main__":
    print(run_social_news_pipeline(limit_per_source=2))

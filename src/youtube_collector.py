"""YouTube Shorts News Collector, Transcriber & Gold LLM Analyzer.

Extracts latest news shorts from major Egyptian news channels, retrieves Arabic transcripts
(with local faster-whisper audio transcription fallback when captions are disabled),
cleans channel boilerplate, runs full Gold LLM analysis (summary, entities, impacts, events,
issues), and stores vectorized chunks in PostgreSQL for RAG retrieval.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import tempfile
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import psycopg2
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi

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

logger = logging.getLogger("youtube_collector")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

CAIRO_TZ = ZoneInfo("Africa/Cairo")

EGYPT_YOUTUBE_CHANNELS = [
    {
        "source_name": "اليوم السابع (يوتيوب)",
        "handle": "@youm7",
        "url": "https://www.youtube.com/@youm7/shorts",
    },
    {
        "source_name": "المصري اليوم (يوتيوب)",
        "handle": "@AlMasryAlYoum",
        "url": "https://www.youtube.com/@AlMasryAlYoum/shorts",
    },
    {
        "source_name": "العربية مصر (يوتيوب)",
        "handle": "@AlArabiyaEgypt",
        "url": "https://www.youtube.com/@AlArabiyaEgypt/shorts",
    },
    {
        "source_name": "القاهرة 24 (يوتيوب)",
        "handle": "cairo24",
        "url": "https://www.youtube.com/channel/UCe4kZbXDz3DCbszW1rY5iUw/shorts",
    },
    {
        "source_name": "إكسترا نيوز (يوتيوب)",
        "handle": "@extranews",
        "url": "https://www.youtube.com/@extranews/shorts",
    },
    {
        "source_name": "صدى البلد (يوتيوب)",
        "handle": "@SadaElbalad",
        "url": "https://www.youtube.com/@SadaElbalad/shorts",
    },
    {
        "source_name": "القاهرة الإخبارية (يوتيوب)",
        "handle": "@AlQaheraNewsTV",
        "url": "https://www.youtube.com/@AlQaheraNewsTV/shorts",
    },
    {
        "source_name": "صدى البلد TV (يوتيوب)",
        "handle": "@baladtv",
        "url": "https://www.youtube.com/@baladtv/shorts",
    },
]

OPEN_DISCOVERY_QUERIES = [
    "أخبار مصر عاجل #shorts",
    "أخبار مصر اليوم #shorts",
    "حوادث مصر اليوم #shorts",
    "اقتصاد مصر أسعار اليوم #shorts",
    "أخبار المحافظات مصر #shorts",
]

OPEN_VIDEO_DISCOVERY_QUERIES = [
    "أخبار مصر اليوم عاجل",
    "نشرة أخبار مصر اليوم",
    "أخبار الاقتصاد المصري اليوم",
    "أخبار المحافظات مصر اليوم",
]

MAX_WHISPER_DURATION_SEC = 480  # 8 minutes safety cap for local CPU Whisper fallback

_SPAM_NOISE_RE = re.compile(
    r"(?:مقلب|تحدي|مهرجان|أغنية|اغنية|كليب|ببجي|فري فاير|ماين كرافت|فيفا|كوميدي|مضحك|رقص|جيمينج|pubg|minecraft|prank|funny)",
    flags=re.IGNORECASE,
)

# Boilerplate patterns commonly appended to Egyptian news YouTube descriptions
_BOILERPLATE_PATTERNS = [
    r"المزيد من التفاصيل والفيديوهات.*",
    r"تابعونا على الصفحات الرسم(?:ية|يه).*",
    r"مواقع التواصل الاجتماعي.*",
    r"كايرو لايف قناة القاهرة 24.*",
    r"موقع فيديو يختص بنشر الفيديوهات.*",
    r"Official\s+(?:Facebook|Twitter|Youtube|Instagram|TikTok)\s*(?:Page)?\s*:?.*",
    r"اشترك في القناة.*",
    r"لمزيد من الأخبار.*",
    r"https?://\S+",
    r"www\.\S+",
    r"#\S+",
]
_BOILERPLATE_RE = re.compile("|".join(_BOILERPLATE_PATTERNS), flags=re.IGNORECASE)
_BRACKET_NOISE_RE = re.compile(
    r"\[(?:موسيقى|تصفيق|ضحك|صوت|Music|Applause|Laughter|__)\]",
    flags=re.IGNORECASE,
)

_WHISPER_MODEL = None


def clean_youtube_text(text: str) -> str:
    """Remove [موسيقى] tags, URLs, hashtags, and channel boilerplate promos."""
    if not text:
        return ""
    cleaned = _BRACKET_NOISE_RE.sub(" ", text)
    cleaned_lines: list[str] = []
    for line in cleaned.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(("http", "www.", "اشترك", "Facebook", "Twitter", "TikTok", "Instagram", "✍️", "⏭", "▶")):
            continue
        line = _BOILERPLATE_RE.sub(" ", line).strip()
        if line:
            cleaned_lines.append(line)
    result = " ".join(cleaned_lines)
    result = re.sub(r"\s{2,}", " ", result).strip()
    return result


def _get_whisper_model():
    """Lazy-load local faster-whisper model once per process."""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL
    try:
        from faster_whisper import WhisperModel

        model_size = os.environ.get("WHISPER_MODEL_SIZE", "base")
        logger.info(f"Loading faster-whisper model '{model_size}' (CPU int8)...")
        _WHISPER_MODEL = WhisperModel(model_size, device="cpu", compute_type="int8")
        return _WHISPER_MODEL
    except Exception as exc:
        logger.warning(f"faster-whisper unavailable: {exc}")
        return None


def transcribe_short_audio_with_whisper(
    video_id: str,
    duration: int = 0,
    max_whisper_duration_sec: int = MAX_WHISPER_DURATION_SEC,
) -> str | None:
    """Download audio to a temp directory and transcribe in Arabic via faster-whisper (with duration cap)."""
    if duration and duration > max_whisper_duration_sec:
        logger.info(
            f"Skipping CPU Whisper for long video {video_id} ({duration}s > {max_whisper_duration_sec}s cap)."
        )
        return None

    model = _get_whisper_model()
    if model is None:
        return None

    url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        with tempfile.TemporaryDirectory(prefix="yt_short_") as tmpdir:
            out_tmpl = os.path.join(tmpdir, f"{video_id}.%(ext)s")
            ydl_opts = {
                "quiet": True,
                "no_warnings": True,
                "format": "bestaudio/best",
                "outtmpl": out_tmpl,
                "noplaylist": True,
                "socket_timeout": 20,
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                audio_path = ydl.prepare_filename(info)

            if not os.path.exists(audio_path):
                # Find any downloaded file in tmpdir
                files = [os.path.join(tmpdir, f) for f in os.listdir(tmpdir)]
                if not files:
                    return None
                audio_path = files[0]

            segments, _info = model.transcribe(
                audio_path,
                language="ar",
                beam_size=3,
                vad_filter=True,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
            cleaned = clean_youtube_text(text)
            if len(cleaned) >= 20:
                logger.info(f"Whisper transcribed {video_id}: {len(cleaned)} chars")
                return cleaned
    except Exception as exc:
        logger.warning(f"Whisper transcription failed for {video_id}: {exc}")
    return None


def fetch_latest_shorts_metadata(channel_url: str, limit: int = 5) -> list[dict[str, Any]]:
    """Fetch metadata for the latest videos or shorts from a YouTube channel tab using yt-dlp."""
    is_shorts_tab = channel_url.rstrip("/").endswith("/shorts")
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "playlist_items": f"1-{limit}",
        "socket_timeout": 15,
        "retries": 2,
        "extractor_retries": 2,
        "source_address": "0.0.0.0",
    }
    items: list[dict[str, Any]] = []
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            res = ydl.extract_info(channel_url, download=False)
            entries = res.get("entries") or []
            for entry in entries:
                if not entry:
                    continue
                vid_id = entry.get("id")
                if not vid_id:
                    continue
                title = (entry.get("title") or "").strip()
                duration = int(entry.get("duration") or 0)
                # Skip active 24/7 livestreams on /videos tab (duration == 0 and not shorts tab)
                if not is_shorts_tab and entry.get("live_status") == "is_live":
                    continue
                if is_shorts_tab or (0 < duration <= 75):
                    canonical_url = f"https://www.youtube.com/shorts/{vid_id}"
                    video_type = "short"
                else:
                    canonical_url = f"https://www.youtube.com/watch?v={vid_id}"
                    video_type = "video"
                thumbnail_url = f"https://i.ytimg.com/vi/{vid_id}/hqdefault.jpg"
                upload_date_str = entry.get("upload_date")
                pub_dt = datetime.now(timezone.utc)
                if upload_date_str and len(upload_date_str) == 8:
                    try:
                        pub_dt = datetime.strptime(upload_date_str, "%Y%m%d").replace(tzinfo=timezone.utc)
                    except ValueError:
                        pass

                items.append({
                    "video_id": vid_id,
                    "title": title,
                    "canonical_url": canonical_url,
                    "thumbnail_url": thumbnail_url,
                    "published_at": pub_dt,
                    "duration": duration,
                    "video_type": video_type,
                })
    except Exception as exc:
        logger.warning(f"Error fetching videos from {channel_url}: {exc}")
    return items


def discover_latest_egypt_news_shorts(
    queries: list[str] | None = None,
    limit_per_query: int = 3,
    max_duration_sec: int = 75,
    include_long_videos: bool = True,
    max_long_duration_sec: int = 3600,
) -> list[dict[str, Any]]:
    """Open YouTube-wide discovery for recent Egyptian news videos (Shorts + Long Videos) across ALL channels."""
    seen_ids: set[str] = set()
    discovered: list[dict[str, Any]] = []

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "playlist_items": f"1-{max(limit_per_query * 3, 10)}",
        "socket_timeout": 15,
        "retries": 2,
        "extractor_retries": 2,
        "source_address": "0.0.0.0",
    }

    search_plan: list[tuple[str, str, int, int]] = []
    for q in (queries or OPEN_DISCOVERY_QUERIES):
        # sp=EgIYAQ%3D%3D -> Short duration (< 4 min)
        search_plan.append((q, "EgIYAQ%3D%3D", 8, max_duration_sec))
    if include_long_videos and not queries:
        for q in OPEN_VIDEO_DISCOVERY_QUERIES:
            # sp=EgIIAg%3D%3D -> Uploaded Today (all video durations)
            search_plan.append((q, "EgIIAg%3D%3D", 15, max_long_duration_sec))

    for q, sp_filter, min_dur, max_dur in search_plan:
        encoded_q = urllib.parse.quote(q)
        search_url = f"https://www.youtube.com/results?search_query={encoded_q}&sp={sp_filter}"
        added_for_q = 0
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                res = ydl.extract_info(search_url, download=False)
                entries = res.get("entries") or []
                for entry in entries:
                    if added_for_q >= limit_per_query:
                        break
                    if not entry:
                        continue
                    vid_id = entry.get("id")
                    if not vid_id or vid_id in seen_ids:
                        continue
                    if entry.get("live_status") == "is_live":
                        continue
                    duration = int(entry.get("duration") or 0)
                    if duration < min_dur or duration > max_dur:
                        continue
                    title = (entry.get("title") or "").strip()
                    if not title or _SPAM_NOISE_RE.search(title):
                        continue
                    channel_name = (entry.get("channel") or entry.get("uploader") or "يوتيوب عام").strip()
                    source_name = f"{channel_name} (يوتيوب)" if "(يوتيوب)" not in channel_name else channel_name
                    is_short = duration <= 75
                    canonical_url = (
                        f"https://www.youtube.com/shorts/{vid_id}"
                        if is_short
                        else f"https://www.youtube.com/watch?v={vid_id}"
                    )

                    seen_ids.add(vid_id)
                    discovered.append(
                        {
                            "video_id": vid_id,
                            "title": title,
                            "canonical_url": canonical_url,
                            "thumbnail_url": f"https://i.ytimg.com/vi/{vid_id}/hqdefault.jpg",
                            "published_at": datetime.now(timezone.utc),
                            "duration": duration,
                            "video_type": "short" if is_short else "video",
                            "source_name": source_name,
                            "discovered_by_query": q,
                        }
                    )
                    added_for_q += 1
        except Exception as exc:
            logger.warning(f"Open discovery failed for query '{q}': {exc}")

    logger.info(f"Open YouTube Discovery found {len(discovered)} candidate videos (Shorts + Long) across YouTube.")
    return discovered


def search_youtube_on_demand(
    question: str,
    limit: int = 3,
    *,
    transcript_only: bool = False,
    trusted_channels_only: bool = False,
) -> list[dict[str, Any]]:
    """Search YouTube live; strict mode returns only relevant, transcript-backed evidence."""
    clean_q = re.sub(r"[؟?!.،,:;\"'()]+", " ", question or "").strip()
    stop_words = {
        "اخر", "آخر", "أخر", "احدث", "أحدث", "جديد", "فيديو", "الفيديو", "فيديوهات", "الفيديوهات",
        "فديو", "فديوهات", "شورت", "شورتس", "مقطع", "مقاطع", "يوتيوب", "اليوتيوب", "قناة", "قناه",
        "عن", "من", "في", "فى", "على", "علي", "ما", "ايه", "إيه", "هات", "هاتلي", "هاتلى", "وريني",
        "عاوز", "عايز", "ممكن", "لو", "سمحت", "اليوم", "النهارده", "النهاردة",
    }
    words = [w for w in clean_q.split() if w not in stop_words]
    search_term = " ".join(words).strip() or clean_q
    if transcript_only and not any(
        marker in _normalize_arabic_for_match(search_term)
        for marker in ("مصر", "قاهره", "جيزه", "اسكندريه", "محافظه", "مصري")
    ):
        search_term = f"{search_term} أخبار مصر"
    if not search_term:
        return []

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "socket_timeout": 12,
    }
    results: list[dict[str, Any]] = []
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            res = ydl.extract_info(f"ytsearch{max(limit + 3, 6)}:{search_term}", download=False)
            entries = res.get("entries") or []
            for idx, entry in enumerate(entries):
                if len(results) >= limit:
                    break
                if not entry:
                    continue
                vid_id = entry.get("id")
                if not vid_id or entry.get("live_status") == "is_live":
                    continue
                title = (entry.get("title") or "").strip()
                if not title:
                    continue
                duration = int(entry.get("duration") or 0)
                channel_name = (entry.get("channel") or entry.get("uploader") or "يوتيوب").strip()
                if trusted_channels_only:
                    channel_norm = _normalize_arabic_for_match(channel_name).lower()
                    trusted_hints = (
                        "اليوم السابع", "youm7", "المصري اليوم", "almasryalyoum", "masry alyoum",
                        "القاهرة 24", "cairo24", "العربية مصر", "alarabiya egypt", "extranews",
                        "اكسترا نيوز", "صدى البلد", "sada elbalad", "القاهرة الاخبارية", "alqahera",
                        "baladtv", "بلد tv",
                    )
                    if not any(_normalize_arabic_for_match(hint).lower() in channel_norm for hint in trusted_hints):
                        continue
                source_name = f"{channel_name} (يوتيوب)" if "(يوتيوب)" not in channel_name else channel_name
                is_short = 0 < duration <= 75
                canonical_url = (
                    f"https://www.youtube.com/shorts/{vid_id}"
                    if is_short
                    else f"https://www.youtube.com/watch?v={vid_id}"
                )
                # Strict fallback mode reads captions from each bounded candidate;
                # titles alone are discovery metadata, never answer evidence.
                transcript = extract_video_transcript(vid_id) if (transcript_only or len(results) < 1) else None
                if transcript_only and (not transcript or len(transcript.strip()) < 80):
                    continue
                summary = transcript[:1200] if transcript and len(transcript) > 40 else f"فيديو من قناة {channel_name}: {title}"
                evidence_text = transcript[:7000] if transcript else title
                chunk_text = f"عنوان الفيديو: {title}\nالمصدر: {source_name}\nنص التفريغ: {evidence_text}"
                upload_date = entry.get("upload_date") or entry.get("release_date")
                published_at = None
                if upload_date and re.fullmatch(r"\d{8}", str(upload_date)):
                    published_at = f"{str(upload_date)[:4]}-{str(upload_date)[4:6]}-{str(upload_date)[6:8]}"
                results.append(
                    {
                        "article_id": -(idx + 1),
                        "title": title,
                        "summary_generated": summary,
                        "source_name": source_name,
                        "category": "فيديو",
                        "tone": "خبري موضوعي",
                        "governorate": None,
                        "published_at": published_at,
                        "canonical_url": canonical_url,
                        "score": 1.0 - (idx * 0.05),
                        "chunks": [chunk_text],
                        "transcript_text": transcript or "",
                        "evidence_type": "youtube_transcript" if transcript else "title_only",
                        "source_type": "youtube",
                        "source_id": vid_id,
                        "relaxation_type": "youtube_live_search",
                    }
                )
    except Exception as exc:
        logger.warning(f"On-demand live YouTube search failed for '{search_term}': {exc}")
    return results


def extract_video_transcript(video_id: str) -> str | None:
    """Fetch auto-generated or manual Arabic transcript for a YouTube video."""
    try:
        yt_api = YouTubeTranscriptApi()
        t_list = yt_api.list(video_id)
        try:
            transcript = t_list.find_transcript(["ar", "ar-EG"])
        except Exception:
            try:
                transcript = t_list.find_transcript(["en"])
            except Exception:
                transcript = next(iter(t_list), None)

        if transcript:
            fetched = transcript.fetch()
            snippets = [s.text.strip() for s in fetched if s.text.strip()]
            if snippets:
                return clean_youtube_text(" ".join(snippets))
    except Exception:
        pass
    return None


def fetch_full_video_details(video_id: str) -> dict[str, Any]:
    """Retrieve full description, tags, and duration for any YouTube video if transcript is missing."""
    url = f"https://www.youtube.com/watch?v={video_id}"
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            return {
                "description": (info.get("description") or "").strip(),
                "tags": info.get("tags") or [],
                "duration": int(info.get("duration") or 0),
                "title": (info.get("title") or "").strip(),
            }
    except Exception as exc:
        logger.debug(f"Could not fetch full details for {video_id}: {exc}")
        return {"description": "", "tags": [], "duration": 0, "title": ""}


def _extract_best_short_content(
    vid_id: str,
    title: str,
    use_whisper_fallback: bool = True,
    duration: int = 0,
) -> tuple[str, str]:
    """Return (cleaned_content_text, extraction_method) using Transcript -> Whisper -> Description."""
    transcript = extract_video_transcript(vid_id)
    if transcript and len(transcript) >= 30:
        return transcript, "youtube_transcript"

    if use_whisper_fallback:
        whisper_text = transcribe_short_audio_with_whisper(vid_id, duration=duration)
        if whisper_text and len(whisper_text) >= 25:
            return whisper_text, "whisper_audio"

    details = fetch_full_video_details(vid_id)
    clean_desc = clean_youtube_text(details.get("description", ""))
    if clean_desc and clean_desc != title:
        return f"{title}. {clean_desc}".strip(), "description"
    return title, "title_only"


def _split_transcript_chunks(
    text: str,
    chunk_size: int = 850,
    overlap: int = 150,
    max_parts: int = 10,
) -> list[str]:
    """Split long video transcripts into overlapping semantic windows for RAG retrieval."""
    clean = (text or "").strip()
    if len(clean) <= 750:
        return []
    parts: list[str] = []
    start = 600  # Part 0 overview already covers the first ~650 chars
    step = max(200, chunk_size - overlap)
    while start < len(clean) and len(parts) < max_parts:
        end = min(len(clean), start + chunk_size)
        snippet = clean[start:end].strip()
        if len(snippet) >= 80:
            parts.append(snippet)
        if end >= len(clean):
            break
        start += step
    return parts


def process_and_ingest_short(
    conn: psycopg2.extensions.connection,
    short_meta: dict[str, Any],
    source_name: str,
    use_whisper_fallback: bool = True,
    use_llm_analysis: bool = True,
    force_update: bool = False,
) -> bool:
    """Extract, transcribe, analyze with Qwen Gold LLM, and ingest a YouTube short into Postgres."""
    canonical_url = short_meta["canonical_url"]
    vid_id = short_meta["video_id"]
    title = (short_meta.get("title") or "").strip()

    if not force_update:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM analyzed_articles WHERE canonical_url = %s;", (canonical_url,))
            if cur.fetchone():
                return False  # Already processed

    # Step 1: Extract content (YouTube Captions -> Whisper Audio -> Cleaned Description)
    duration = int(short_meta.get("duration") or 0)
    content_text, method = _extract_best_short_content(
        vid_id, title, use_whisper_fallback=use_whisper_fallback, duration=duration
    )
    combined_text = f"{title}\n{content_text}"

    # Step 2: Default rule-based metadata (used as fallback if LLM is disabled/fails)
    norm_combined = _normalize_arabic_for_match(combined_text)
    govs = _detect_all_governorates_from_text(norm_combined)
    gov = govs[0] if govs else None
    cat = _detect_category_from_text(norm_combined) or "مجتمع"
    tone = "خبري موضوعي"
    if any(w in combined_text for w in ("شهيد", "ضحية", "مصرع", "انهيار", "حادث", "كارثة", "حريق", "غرق")):
        tone = "سلبي"
    elif any(w in combined_text for w in ("إنجاز", "افتتاح", "تطوير", "فوز", "نجاح", "طفرة", "تكريم")):
        tone = "إيجابي"
    summary = content_text[:320] if len(content_text) > 40 else title

    pub_at = short_meta.get("published_at")
    pub_iso = pub_at.isoformat() if isinstance(pub_at, datetime) else (str(pub_at) if pub_at else "")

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

    # Step 3: Run Gold LLM Analysis (Qwen) to produce clean Arabic summary, entities, impacts, events, issues
    if use_llm_analysis and len(content_text.strip()) >= 20:
        try:
            analyzed = analyze_single_article(
                {
                    "canonical_url": canonical_url,
                    "source_name": source_name,
                    "title": title,
                    "published_at": pub_iso,
                    "article_text": content_text,
                }
            )
            gold_article.update(analyzed)
            gold_article["published_at"] = pub_at
            cat = gold_article.get("category") or cat
            tone = gold_article.get("tone") or tone
            summary = gold_article.get("summary_generated") or summary

            # Refine governorate from LLM event locations / issues if rule-based missed it
            if not gov:
                ev = gold_article.get("event") or {}
                for loc in ev.get("locations") or []:
                    if isinstance(loc, dict) and loc.get("governorate"):
                        gov = loc["governorate"]
                        break
            if not gov:
                for iss in gold_article.get("issues") or []:
                    if isinstance(iss, dict) and iss.get("governorate_name"):
                        gov = iss["governorate_name"]
                        break
        except Exception as llm_exc:
            logger.warning(f"LLM analysis failed for short {vid_id}, using rule-based fallback: {llm_exc}")

    # Step 4: Build Multi-Chunks (Overview + Sliding-Window Transcript Parts) & Batch Embed BEFORE opening DB write lock
    entity_names = [e.get("name", "") for e in (gold_article.get("entities") or []) if e.get("name")]
    entities_line = f"الكيانات: {'، '.join(entity_names[:8])}\n" if entity_names else ""
    overview_chunk = (
        f"عنوان الفيديو: {title}\n"
        f"المصدر: {source_name}\n"
        f"القسم: {cat}\n"
        f"المحافظة: {gov or 'عام'}\n"
        f"{entities_line}"
        f"الملخص: {summary}\n"
        f"تفريغ المقطع:\n{content_text[:650]}"
    )

    extra_parts = _split_transcript_chunks(content_text)
    chunk_records: list[tuple[int, str, str]] = [(0, "overview", overview_chunk)]
    for part_idx, part_body in enumerate(extra_parts, start=1):
        part_text = (
            f"عنوان الفيديو: {title}\n"
            f"المصدر: {source_name} | الجزء {part_idx}\n"
            f"المحافظة: {gov or 'عام'}\n"
            f"{part_body}"
        )
        chunk_records.append((part_idx, "transcript_part", part_text))

    vecs: list[list[float] | None] = [None] * len(chunk_records)
    try:
        from src.rag_engine import embed_texts_ollama

        computed = embed_texts_ollama([c[2] for c in chunk_records])
        if computed and len(computed) == len(chunk_records):
            vecs = computed
    except Exception as embed_err:
        logger.warning(f"Embedding generation failed for video {vid_id}: {embed_err}")

    # Step 5: Fast atomic Upsert into Gold Postgres tables + article_chunks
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

        for (c_idx, c_type, c_text), vec in zip(chunk_records, vecs):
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
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (article_id, chunk_index) DO UPDATE SET
                    chunk_type = EXCLUDED.chunk_type,
                    chunk_text = EXCLUDED.chunk_text,
                    category = EXCLUDED.category,
                    governorate = EXCLUDED.governorate,
                    embedding = COALESCE(EXCLUDED.embedding, article_chunks.embedding),
                    updated_at = NOW();
                """,
                (
                    article_id,
                    c_idx,
                    c_type,
                    c_text,
                    cat,
                    gov,
                    source_name,
                    pub_at,
                    vec,
                ),
            )

    conn.commit()
    vtype = short_meta.get("video_type") or ("short" if "/shorts/" in canonical_url else "video")
    logger.info(
        f"Ingested YouTube [{vtype}|{method}]: [{source_name}] {title[:52]}... "
        f"(Gov: {gov}, Cat: {cat}, Chunks: {len(chunk_records)}, Entities: {len(gold_article.get('entities') or [])})"
    )
    return True


def _clear_rag_cache() -> None:
    try:
        from src.rag_engine import _GLOBAL_RAG_CACHE

        _GLOBAL_RAG_CACHE.clear()
    except Exception:
        pass


def run_youtube_shorts_pipeline(
    limit_per_channel: int = 5,
    use_whisper_fallback: bool = True,
    use_llm_analysis: bool = True,
    include_open_discovery: bool = True,
    discovery_limit_per_query: int = 3,
    include_long_videos: bool = True,
) -> dict[str, int]:
    """Ingest latest YouTube news (Shorts + Long Videos) from registered channels + open discovery."""
    total_fetched = 0
    total_ingested = 0
    discovered_fetched = 0
    discovered_ingested = 0
    cfg = get_db_config()

    with psycopg2.connect(**cfg) as conn:
        if limit_per_channel > 0:
            for ch in EGYPT_YOUTUBE_CHANNELS:
                name = ch["source_name"]
                shorts_url = ch["url"]
                tab_urls = [shorts_url]
                if include_long_videos and shorts_url.rstrip("/").endswith("/shorts"):
                    tab_urls.append(shorts_url.rstrip("/")[:-len("/shorts")] + "/videos")

                for tab_url in tab_urls:
                    tab_label = "shorts" if tab_url.endswith("/shorts") else "videos"
                    logger.info(f"Fetching latest {tab_label} from {name}...")
                    items = fetch_latest_shorts_metadata(tab_url, limit=limit_per_channel)
                    total_fetched += len(items)
                    for s in items:
                        try:
                            if process_and_ingest_short(
                                conn,
                                s,
                                source_name=name,
                                use_whisper_fallback=use_whisper_fallback,
                                use_llm_analysis=use_llm_analysis,
                            ):
                                total_ingested += 1
                        except Exception as exc:
                            conn.rollback()
                            logger.error(f"Failed ingesting {tab_label} {s.get('video_id')}: {exc}")

        if include_open_discovery and discovery_limit_per_query > 0:
            discovered = discover_latest_egypt_news_shorts(
                limit_per_query=discovery_limit_per_query,
                include_long_videos=include_long_videos,
            )
            discovered_fetched = len(discovered)
            total_fetched += discovered_fetched
            for s in discovered:
                try:
                    src_name = s.get("source_name") or "يوتيوب عام (يوتيوب)"
                    if process_and_ingest_short(
                        conn,
                        s,
                        source_name=src_name,
                        use_whisper_fallback=use_whisper_fallback,
                        use_llm_analysis=use_llm_analysis,
                    ):
                        discovered_ingested += 1
                        total_ingested += 1
                except Exception as exc:
                    conn.rollback()
                    logger.error(f"Failed ingesting discovered video {s.get('video_id')}: {exc}")

    _clear_rag_cache()
    logger.info(
        f"Finished YouTube Pipeline: Fetched {total_fetched} (Open Discovery: {discovered_fetched}), "
        f"Ingested {total_ingested} new videos (Open Discovery: {discovered_ingested})."
    )
    return {
        "total_fetched": total_fetched,
        "total_ingested": total_ingested,
        "discovered_fetched": discovered_fetched,
        "discovered_ingested": discovered_ingested,
    }


def reprocess_existing_shorts(
    limit: int = 20,
    use_whisper_fallback: bool = True,
    use_llm_analysis: bool = True,
) -> dict[str, int]:
    """Upgrade already-ingested YouTube Shorts with Whisper transcription and full Gold LLM analysis."""
    cfg = get_db_config()
    updated = 0
    with psycopg2.connect(**cfg) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT canonical_url, source_name, title, published_at
                FROM analyzed_articles
                WHERE canonical_url LIKE 'https://www.youtube.com/shorts/%%'
                ORDER BY published_at DESC NULLS LAST
                LIMIT %s;
                """,
                (limit,),
            )
            rows = cur.fetchall()

        for canonical_url, source_name, title, published_at in rows:
            vid_id = canonical_url.rstrip("/").split("/")[-1]
            meta = {
                "video_id": vid_id,
                "canonical_url": canonical_url,
                "title": title or "",
                "published_at": published_at or datetime.now(timezone.utc),
            }
            try:
                if process_and_ingest_short(
                    conn,
                    meta,
                    source_name=source_name or "يوتيوب",
                    use_whisper_fallback=use_whisper_fallback,
                    use_llm_analysis=use_llm_analysis,
                    force_update=True,
                ):
                    updated += 1
            except Exception as exc:
                conn.rollback()
                logger.error(f"Failed reprocessing short {vid_id}: {exc}")

    _clear_rag_cache()
    return {"total_checked": len(rows), "updated": updated}


if __name__ == "__main__":
    res = run_youtube_shorts_pipeline(limit_per_channel=3)
    print("Result:", res)

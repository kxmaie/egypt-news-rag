"""FastAPI backend serving live Egypt News Gold data & 3D Globe UI."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import psycopg2
from psycopg2.extras import RealDictCursor
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db_loader import get_db_config

WEB_DIR = PROJECT_ROOT / "web"

# Real lat/lon coordinates for all 27 official Egyptian governorates
GOVERNORATES_COORDS: dict[str, tuple[float, float]] = {
    "القاهرة": (30.0444, 31.2357),
    "الجيزة": (30.0131, 31.2089),
    "الإسكندرية": (31.2001, 29.9187),
    "الدقهلية": (31.0409, 31.3785),
    "البحر الأحمر": (27.2579, 33.8116),
    "البحيرة": (31.0379, 30.4726),
    "الفيوم": (29.3084, 30.8428),
    "الغربية": (30.7865, 31.0004),
    "الإسماعيلية": (30.5965, 32.2715),
    "المنوفية": (30.5526, 31.0090),
    "المنيا": (28.0871, 30.7618),
    "القليوبية": (30.4660, 31.1848),
    "الوادي الجديد": (25.4514, 30.5463),
    "السويس": (29.9668, 32.5498),
    "أسوان": (24.0889, 32.8998),
    "أسيوط": (27.1809, 31.1837),
    "بني سويف": (29.0661, 31.0994),
    "بورسعيد": (31.2653, 32.3019),
    "دمياط": (31.4175, 31.8144),
    "الشرقية": (30.5877, 31.5020),
    "جنوب سيناء": (28.2364, 33.6254),
    "كفر الشيخ": (31.1107, 30.9388),
    "مطروح": (31.3543, 27.2373),
    "الأقصر": (25.6872, 32.6396),
    "قنا": (26.1551, 32.7160),
    "شمال سيناء": (31.1321, 33.8033),
    "سوهاج": (26.5569, 31.6948),
}

app = FastAPI(title="Egypt News Intelligence & Globe UI", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_conn():
    return psycopg2.connect(**get_db_config(), cursor_factory=RealDictCursor, connect_timeout=10)


@app.get("/")
def serve_index():
    return FileResponse(WEB_DIR / "index.html")


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM analyzed_articles) AS total_articles,
                (SELECT COUNT(*) FROM article_events) AS total_events,
                (SELECT COUNT(*) FROM article_issues) AS total_issues,
                (SELECT COUNT(*) FROM high_impact_alerts) AS total_alerts,
                (SELECT COUNT(*) FROM story_clusters WHERE unique_media_count > 1) AS multi_source_clusters,
                (SELECT COUNT(*) FROM article_entities) AS total_entities;
            """
        )
        counts = dict(cur.fetchone() or {})

        cur.execute(
            """
            SELECT category, COUNT(*) AS count
            FROM analyzed_articles
            GROUP BY category
            ORDER BY count DESC;
            """
        )
        categories = [dict(r) for r in cur.fetchall()]

        cur.execute(
            """
            SELECT source_name, COUNT(*) AS count
            FROM analyzed_articles
            GROUP BY source_name
            ORDER BY count DESC;
            """
        )
        sources = [dict(r) for r in cur.fetchall()]

        cur.execute(
            """
            SELECT generated_at_cairo, window_hours, articles_evaluated, digest_payload
            FROM daily_digests
            ORDER BY generated_at_cairo DESC
            LIMIT 1;
            """
        )
        digest_row = cur.fetchone()
        latest_digest = dict(digest_row) if digest_row else None

    return {
        "counts": counts,
        "categories": categories,
        "sources": sources,
        "latest_digest": latest_digest,
    }


@app.get("/api/high-impact")
def get_high_impact(
    limit: int = Query(default=500, ge=1, le=5000),
    label: str | None = Query(default=None),
    only_new_logic: bool = Query(default=False),
) -> dict[str, Any]:
    clauses = []
    params: list[Any] = []
    if label:
        clauses.append("impact_label = %s")
        params.append(label)
    if only_new_logic:
        clauses.append("alert_reason IS NOT NULL")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)

    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                id,
                canonical_url,
                source_name,
                category,
                tone,
                title,
                impact_label,
                impact_level,
                impact_scope,
                alert_reason,
                confidence_score,
                rationale,
                evidence,
                published_at,
                alerted_at
            FROM high_impact_alerts
            {where_sql}
            ORDER BY published_at DESC NULLS LAST, confidence_score DESC
            LIMIT %s;
            """,
            params,
        )
        rows = [dict(r) for r in cur.fetchall()]
    return {"count": len(rows), "alerts": rows}


@app.get("/api/governorates")
def get_governorates_summary() -> dict[str, Any]:
    """Return all 27 Egyptian governorates with live news/events/issues counts."""
    gov_names = list(GOVERNORATES_COORDS.keys())
    stats: dict[str, dict[str, Any]] = {
        name: {
            "name": name,
            "lat": lat,
            "lon": lon,
            "articles_count": 0,
            "events_count": 0,
            "issues_count": 0,
        }
        for name, (lat, lon) in GOVERNORATES_COORDS.items()
    }

    with _get_conn() as conn, conn.cursor() as cur:
        # 1. Events per governorate
        cur.execute(
            """
            SELECT governorate, COUNT(DISTINCT event_id) AS cnt
            FROM event_locations
            WHERE governorate = ANY(%s)
            GROUP BY governorate;
            """,
            (gov_names,),
        )
        for r in cur.fetchall():
            stats[r["governorate"]]["events_count"] = int(r["cnt"])

        # 2. Issues per governorate
        cur.execute(
            """
            SELECT governorate_name, COUNT(*) AS cnt
            FROM article_issues
            WHERE governorate_name = ANY(%s)
            GROUP BY governorate_name;
            """,
            (gov_names,),
        )
        for r in cur.fetchall():
            stats[r["governorate_name"]]["issues_count"] = int(r["cnt"])

        # 3. Articles mentioning each governorate (via event_locations, article_issues, or entities)
        cur.execute(
            """
            WITH gov_mentions AS (
                SELECT el.governorate AS gov, ae.article_id
                FROM event_locations el
                JOIN article_events ae ON ae.id = el.event_id
                WHERE el.governorate = ANY(%s)
                UNION
                SELECT ai.governorate_name AS gov, ai.article_id
                FROM article_issues ai
                WHERE ai.governorate_name = ANY(%s)
                UNION
                SELECT ent.entity_name AS gov, ent.article_id
                FROM article_entities ent
                WHERE ent.entity_name = ANY(%s)
            )
            SELECT gov, COUNT(DISTINCT article_id) AS cnt
            FROM gov_mentions
            GROUP BY gov;
            """,
            (gov_names, gov_names, gov_names),
        )
        for r in cur.fetchall():
            stats[r["gov"]]["articles_count"] = int(r["cnt"])

    items = sorted(stats.values(), key=lambda x: (x["articles_count"], x["events_count"]), reverse=True)
    return {"governorates": items}


@app.get("/api/governorates/{gov_name}")
def get_governorate_details(gov_name: str, limit: int = Query(default=1000, ge=1, le=5000)) -> dict[str, Any]:
    """Return live articles, events, and issues for a specific Egyptian governorate."""
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            WITH matched_articles AS (
                SELECT DISTINCT ae.article_id
                FROM event_locations el
                JOIN article_events ae ON ae.id = el.event_id
                WHERE el.governorate = %s
                UNION
                SELECT DISTINCT article_id
                FROM article_issues
                WHERE governorate_name = %s
                UNION
                SELECT DISTINCT article_id
                FROM article_entities
                WHERE entity_name = %s
            )
            SELECT
                aa.id,
                aa.canonical_url,
                aa.source_name,
                aa.title,
                aa.published_at,
                aa.category,
                aa.tone,
                aa.summary_generated,
                cia.impact_label,
                cia.impact_level,
                cia.impact_scope,
                cia.confidence_score
            FROM analyzed_articles aa
            JOIN matched_articles ma ON ma.article_id = aa.id
            LEFT JOIN country_impact_assessments cia
                ON cia.article_id = aa.id AND cia.country_code = 'EG'
            ORDER BY aa.published_at DESC NULLS LAST
            LIMIT %s;
            """,
            (gov_name, gov_name, gov_name, limit),
        )
        articles = [dict(r) for r in cur.fetchall()]

        cur.execute(
            """
            SELECT
                ae.id,
                ae.event_title,
                ae.event_description,
                ae.event_type,
                ae.action,
                ae.event_status,
                ae.event_date,
                ae.expected_outcome,
                el.city,
                aa.source_name,
                aa.canonical_url,
                aa.published_at
            FROM article_events ae
            JOIN event_locations el ON el.event_id = ae.id
            JOIN analyzed_articles aa ON aa.id = ae.article_id
            WHERE el.governorate = %s
            ORDER BY aa.published_at DESC NULLS LAST
            LIMIT %s;
            """,
            (gov_name, limit),
        )
        events = [dict(r) for r in cur.fetchall()]

        cur.execute(
            """
            SELECT
                ai.id,
                ai.sector,
                ai.issue_type,
                ai.issue_description,
                ai.severity,
                ai.evidence,
                aa.title,
                aa.source_name,
                aa.canonical_url,
                aa.published_at
            FROM article_issues ai
            JOIN analyzed_articles aa ON aa.id = ai.article_id
            WHERE ai.governorate_name = %s
            ORDER BY aa.published_at DESC NULLS LAST
            LIMIT %s;
            """,
            (gov_name, limit),
        )
        issues = [dict(r) for r in cur.fetchall()]

    coords = GOVERNORATES_COORDS.get(gov_name)
    return {
        "governorate": gov_name,
        "coords": {"lat": coords[0], "lon": coords[1]} if coords else None,
        "articles": articles,
        "events": events,
        "issues": issues,
    }


@app.get("/api/clusters")
def get_story_clusters(limit: int = Query(default=200, ge=1, le=2000)) -> dict[str, Any]:
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                cluster_id,
                main_title,
                category,
                summary,
                egypt_impact_label,
                confidence_score,
                latest_published_at,
                sources_count,
                unique_media_count
            FROM story_clusters
            WHERE unique_media_count > 1
            ORDER BY unique_media_count DESC, latest_published_at DESC NULLS LAST
            LIMIT %s;
            """,
            (limit,),
        )
        clusters = [dict(r) for r in cur.fetchall()]
        for cl in clusters:
            cur.execute(
                """
                SELECT
                    sca.source_name,
                    sca.title,
                    sca.canonical_url,
                    sca.tone,
                    sca.published_at,
                    sca.egypt_label,
                    aa.summary_generated,
                    ae.id AS event_id,
                    ae.event_date,
                    ae.event_status
                FROM story_cluster_articles sca
                LEFT JOIN analyzed_articles aa
                    ON aa.canonical_url = sca.canonical_url
                LEFT JOIN article_events ae
                    ON ae.article_id = aa.id
                WHERE sca.cluster_id = %s
                ORDER BY sca.published_at DESC NULLS LAST;
                """,
                (cl["cluster_id"],),
            )
            cl["sources"] = [dict(s) for s in cur.fetchall()]
    return {"clusters": clusters}


@app.get("/api/data-quality")
def get_data_quality_metrics() -> dict[str, Any]:
    """Return empirical data completeness, scraping health, and analysis failure rates per source."""
    import json

    summary_path = PROJECT_ROOT / "data" / "latest_run_summary.json"
    run_summary = {}
    if summary_path.exists():
        try:
            run_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            run_summary = {}
    source_health_map = run_summary.get("source_health") or {}

    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                aa.source_name,
                COUNT(*) AS analyzed_total,
                COUNT(aa.published_at) AS with_published_date,
                COUNT(*) FILTER (WHERE length(trim(aa.summary_generated)) >= 60) AS with_sufficient_summary,
                COUNT(ae.event_date) AS with_explicit_event_date,
                (
                    SELECT COUNT(*)
                    FROM llm_failures lf
                    WHERE lf.source_name = aa.source_name
                ) AS llm_failures_count
            FROM analyzed_articles aa
            LEFT JOIN article_events ae ON ae.article_id = aa.id
            GROUP BY aa.source_name
            ORDER BY analyzed_total DESC;
            """
        )
        db_sources = [dict(r) for r in cur.fetchall()]

        cur.execute(
            """
            SELECT
                COUNT(*) AS total_articles,
                COUNT(published_at) AS total_with_date,
                COUNT(*) FILTER (WHERE length(trim(summary_generated)) >= 60) AS total_with_summary,
                (SELECT COUNT(*) FROM llm_failures) AS total_llm_failures,
                (SELECT COUNT(*) FROM article_chunks WHERE embedding IS NOT NULL) AS embedded_chunks,
                (SELECT COUNT(*) FROM article_chunks) AS total_chunks
            FROM analyzed_articles;
            """
        )
        overall = dict(cur.fetchone() or {})

    per_source = []
    for row in db_sources:
        sname = row["source_name"]
        sh = source_health_map.get(sname) or {}
        total = max(1, int(row["analyzed_total"]))
        failures = int(row["llm_failures_count"] or 0)
        per_source.append(
            {
                "source_name": sname,
                "analyzed_total": int(row["analyzed_total"]),
                "date_completeness_pct": round(100.0 * int(row["with_published_date"]) / total, 1),
                "summary_completeness_pct": round(100.0 * int(row["with_sufficient_summary"]) / total, 1),
                "explicit_event_date_count": int(row["with_explicit_event_date"]),
                "llm_failures_count": failures,
                "llm_failure_rate_pct": round(100.0 * failures / (total + failures), 2),
                "avg_word_count": sh.get("avg_word_count", 0),
                "dropped_short_in_last_run": sh.get("dropped_short_in_run", 0),
                "extraction_status": sh.get("extraction_status", "healthy"),
            }
        )

    tot_art = max(1, int(overall.get("total_articles", 1)))
    tot_fail = int(overall.get("total_llm_failures", 0))
    return {
        "last_scrape_cairo": run_summary.get("cairo_timestamp"),
        "overall": {
            "total_articles": int(overall.get("total_articles", 0)),
            "date_completeness_pct": round(100.0 * int(overall.get("total_with_date", 0)) / tot_art, 1),
            "summary_completeness_pct": round(100.0 * int(overall.get("total_with_summary", 0)) / tot_art, 1),
            "llm_failures_total": tot_fail,
            "llm_success_rate_pct": round(100.0 * tot_art / (tot_art + tot_fail), 2),
            "rag_embedding_coverage_pct": round(
                100.0 * int(overall.get("embedded_chunks", 0)) / max(1, int(overall.get("total_chunks", 1))),
                1,
            ),
        },
        "sources": per_source,
    }


@app.get("/api/issues")
def get_all_issues(
    severity: str | None = Query(default=None),
    sector: str | None = Query(default=None),
    limit: int = Query(default=500, ge=1, le=5000),
) -> dict[str, Any]:
    clauses: list[str] = []
    params: list[Any] = []
    if severity:
        clauses.append("ai.severity = %s")
        params.append(severity)
    if sector:
        clauses.append("ai.sector = %s")
        params.append(sector)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)

    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                ai.id,
                ai.sector,
                ai.issue_type,
                ai.issue_description,
                ai.governorate_name,
                ai.severity,
                ai.evidence,
                aa.title,
                aa.source_name,
                aa.canonical_url,
                aa.published_at
            FROM article_issues ai
            JOIN analyzed_articles aa ON aa.id = ai.article_id
            {where_sql}
            ORDER BY
                CASE ai.severity
                    WHEN 'حرج' THEN 1
                    WHEN 'مرتفع' THEN 2
                    WHEN 'متوسط' THEN 3
                    ELSE 4
                END,
                aa.published_at DESC NULLS LAST
            LIMIT %s;
            """,
            params,
        )
        rows = [dict(r) for r in cur.fetchall()]
    return {"count": len(rows), "issues": rows}


@app.get("/api/events")
def get_all_events(
    status: str | None = Query(default=None),
    limit: int = Query(default=500, ge=1, le=5000),
) -> dict[str, Any]:
    clauses: list[str] = []
    params: list[Any] = []
    if status:
        clauses.append("ae.event_status = %s")
        params.append(status)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)

    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                ae.id,
                ae.event_title,
                ae.event_description,
                ae.event_type,
                ae.action,
                ae.event_status,
                ae.event_date,
                ae.expected_outcome,
                aa.source_name,
                aa.canonical_url,
                aa.published_at,
                COALESCE((SELECT MAX(sc.unique_media_count)
                          FROM story_cluster_articles sca
                          JOIN story_clusters sc ON sc.cluster_id = sca.cluster_id
                          WHERE sca.article_id = aa.id), 1) AS source_coverage,
                (
                    SELECT string_agg(DISTINCT COALESCE(el.governorate, el.city), '، ')
                    FROM event_locations el
                    WHERE el.event_id = ae.id
                ) AS locations_label
            FROM article_events ae
            JOIN analyzed_articles aa ON aa.id = ae.article_id
            {where_sql}
            ORDER BY aa.published_at DESC NULLS LAST
            LIMIT %s;
            """,
            params,
        )
        rows = [dict(r) for r in cur.fetchall()]
    return {"count": len(rows), "events": rows}


@app.get("/api/events/{event_id}")
def get_event_timeline(event_id: int) -> dict[str, Any]:
    """Return one event and its linked publication timeline, when a story cluster exists."""
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT ae.id, ae.article_id, ae.event_title, ae.event_description,
                   ae.event_type, ae.action, ae.event_status, ae.event_date,
                   ae.expected_outcome, aa.title AS article_title,
                   aa.source_name, aa.canonical_url, aa.published_at,
                   COALESCE((SELECT string_agg(DISTINCT COALESCE(el.governorate, el.city), '، ')
                             FROM event_locations el WHERE el.event_id = ae.id), '') AS locations_label
            FROM article_events ae
            JOIN analyzed_articles aa ON aa.id = ae.article_id
            WHERE ae.id = %s;
            """,
            (event_id,),
        )
        event = cur.fetchone()
        if not event:
            return {"event": None, "timeline": []}
        event = dict(event)
        cur.execute(
            """
            SELECT cluster_id FROM story_cluster_articles
            WHERE article_id = %s ORDER BY cluster_id LIMIT 1;
            """,
            (event["article_id"],),
        )
        cluster = cur.fetchone()
        if cluster:
            cur.execute(
                """
                SELECT sca.article_id, sca.source_name, sca.title, sca.canonical_url,
                       sca.published_at, sca.tone, aa.summary_generated,
                       ae.event_date, ae.event_title
                FROM story_cluster_articles sca
                LEFT JOIN analyzed_articles aa ON aa.id = sca.article_id
                LEFT JOIN article_events ae ON ae.article_id = sca.article_id
                WHERE sca.cluster_id = %s
                ORDER BY sca.published_at ASC NULLS LAST;
                """,
                (cluster["cluster_id"],),
            )
            timeline = [dict(row) for row in cur.fetchall()]
        else:
            timeline = [{
                "article_id": event["article_id"],
                "source_name": event["source_name"],
                "title": event["article_title"],
                "canonical_url": event["canonical_url"],
                "published_at": event["published_at"],
                "event_date": event["event_date"],
                "event_title": event["event_title"],
            }]
    return {"event": event, "timeline": timeline}


@app.get("/api/personalized-feed")
def get_personalized_feed(
    governorate: str | None = Query(default=None, max_length=80),
    category: str | None = Query(default=None, max_length=80),
    days: int = Query(default=1, ge=1, le=30),
    limit: int = Query(default=40, ge=1, le=100),
) -> dict[str, Any]:
    """A lightweight personalized feed; preferences are owned by the browser, not stored server-side."""
    clauses = ["aa.published_at >= NOW() - (%s * INTERVAL '1 day')"]
    params: list[Any] = [days]
    if category:
        clauses.append("aa.category = %s")
        params.append(category)
    if governorate:
        clauses.append("""(
            EXISTS (SELECT 1 FROM article_events ev JOIN event_locations el ON el.event_id = ev.id
                    WHERE ev.article_id = aa.id AND (el.governorate = %s OR el.city = %s))
            OR EXISTS (SELECT 1 FROM article_issues ai WHERE ai.article_id = aa.id AND ai.governorate_name = %s)
            OR EXISTS (SELECT 1 FROM article_entities ent WHERE ent.article_id = aa.id AND ent.entity_name = %s)
        )""")
        params.extend([governorate] * 4)
    params.append(limit)
    where_sql = " AND ".join(clauses)
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT aa.id, aa.title, aa.source_name, aa.category, aa.summary_generated,
                   aa.canonical_url, aa.published_at,
                   COALESCE((SELECT MAX(sc.unique_media_count)
                             FROM story_cluster_articles sca
                             JOIN story_clusters sc ON sc.cluster_id = sca.cluster_id
                             WHERE sca.article_id = aa.id), 1) AS source_coverage,
                   (ae.event_date IS NOT NULL) AS has_explicit_event_date,
                   ae.event_date,
                   CASE WHEN COALESCE((SELECT MAX(sc.unique_media_count)
                                      FROM story_cluster_articles sca
                                      JOIN story_clusters sc ON sc.cluster_id = sca.cluster_id
                                      WHERE sca.article_id = aa.id), 1) > 1
                        THEN 'تغطية متعددة المصادر' ELSE 'مصدر واحد في الأرشيف' END AS coverage_label
            FROM analyzed_articles aa
            LEFT JOIN article_events ae ON ae.article_id = aa.id
            WHERE {where_sql}
            ORDER BY aa.published_at DESC NULLS LAST, aa.id DESC
            LIMIT %s;
            """,
            params,
        )
        rows = [dict(row) for row in cur.fetchall()]
    return {"count": len(rows), "articles": rows, "filters": {"governorate": governorate, "category": category, "days": days}}


@app.get("/api/entities/top")
def get_top_entities(
    entity_type: str | None = Query(default=None),
    limit: int = Query(default=18, ge=1, le=60),
) -> dict[str, Any]:
    clauses = ["length(entity_name) >= 2"]
    params: list[Any] = []
    if entity_type:
        clauses.append("entity_type = %s")
        params.append(entity_type)
    where_sql = f"WHERE {' AND '.join(clauses)}"
    params.append(limit)

    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                entity_name,
                entity_type,
                COUNT(DISTINCT article_id) AS mentions_count
            FROM article_entities
            {where_sql}
            GROUP BY entity_name, entity_type
            ORDER BY mentions_count DESC
            LIMIT %s;
            """,
            params,
        )
        rows = [dict(r) for r in cur.fetchall()]
    return {"entities": rows}


@app.get("/api/entities/{entity_name}/articles")
def get_entity_articles(
    entity_name: str,
    limit: int = Query(default=300, ge=1, le=2000),
) -> dict[str, Any]:
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT
                aa.id,
                aa.title,
                aa.source_name,
                aa.category,
                aa.summary_generated,
                aa.canonical_url,
                aa.published_at,
                cia.impact_label
            FROM article_entities ae
            JOIN analyzed_articles aa ON aa.id = ae.article_id
            LEFT JOIN country_impact_assessments cia
                ON cia.article_id = aa.id AND cia.country_code = 'EG'
            WHERE ae.entity_name = %s
            ORDER BY aa.published_at DESC NULLS LAST
            LIMIT %s;
            """,
            (entity_name, limit),
        )
        rows = [dict(r) for r in cur.fetchall()]
    return {"entity_name": entity_name, "articles": rows}


@app.get("/api/articles")
def get_all_articles(
    q: str | None = Query(default=None),
    category: str | None = Query(default=None),
    source: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    clauses: list[str] = []
    params: list[Any] = []
    if q and q.strip():
        like_pat = f"%{q.strip()}%"
        clauses.append("(aa.title ILIKE %s OR aa.summary_generated ILIKE %s)")
        params.extend([like_pat, like_pat])
    if category and category.strip():
        clauses.append("aa.category = %s")
        params.append(category.strip())
    if source and source.strip():
        clauses.append("aa.source_name = %s")
        params.append(source.strip())
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            f"SELECT COUNT(*) AS total FROM analyzed_articles aa {where_sql};",
            params,
        )
        total = int((cur.fetchone() or {}).get("total", 0))

        cur.execute(
            f"""
            SELECT
                aa.id,
                aa.canonical_url,
                aa.source_name,
                aa.title,
                aa.published_at,
                aa.category,
                aa.tone,
                aa.summary_generated,
                cia.impact_label,
                cia.impact_level,
                cia.impact_scope,
                cia.confidence_score
            FROM analyzed_articles aa
            LEFT JOIN country_impact_assessments cia
                ON cia.article_id = aa.id AND cia.country_code = 'EG'
            {where_sql}
            ORDER BY aa.published_at DESC NULLS LAST
            LIMIT %s OFFSET %s;
            """,
            params + [limit, offset],
        )
        rows = [dict(r) for r in cur.fetchall()]
    return {"total": total, "count": len(rows), "articles": rows}


from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from src.rag_engine import (
    answer_question_with_rag,
    answer_question_with_rag_stream,
    sync_rag_chunks_and_embeddings,
)


class RagAskRequest(BaseModel):
    question: str
    governorate: str | None = None
    category: str | None = None
    days: int | None = None
    top_k: int = 5
    history: list[dict[str, str]] | None = None
    discovery_approved: bool = False


@app.post("/api/rag/ask")
def rag_ask(req: RagAskRequest) -> dict[str, Any]:
    return answer_question_with_rag(
        question=req.question,
        governorate=req.governorate or None,
        category=req.category or None,
        days=req.days if (req.days and req.days > 0) else None,
        top_k=max(1, min(10, req.top_k)),
        history=req.history or None,
        discovery_approved=req.discovery_approved,
    )


@app.post("/api/rag/ask/stream")
def rag_ask_stream(req: RagAskRequest) -> StreamingResponse:
    """Stream real-time tokens and sources via Server-Sent Events (SSE)."""
    return StreamingResponse(
        answer_question_with_rag_stream(
            question=req.question,
            governorate=req.governorate or None,
            category=req.category or None,
            days=req.days if (req.days and req.days > 0) else None,
            top_k=max(1, min(10, req.top_k)),
            history=req.history or None,
            discovery_approved=req.discovery_approved,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/rag/sync")
def rag_sync() -> dict[str, Any]:
    return sync_rag_chunks_and_embeddings()


@app.get("/api/shorts")
@app.get("/api/youtube")
def get_youtube_shorts(
    q: str | None = Query(default=None),
    source: str | None = Query(default=None),
    video_type: str | None = Query(default=None),
    limit: int = Query(default=60, ge=1, le=500),
) -> dict[str, Any]:
    """Return ingested YouTube videos (Shorts + Long Videos) with video_id, thumbnails, and Gold analysis."""
    if video_type == "short":
        clauses = ["aa.canonical_url LIKE 'https://www.youtube.com/shorts/%%'"]
    elif video_type == "video":
        clauses = ["aa.canonical_url LIKE 'https://www.youtube.com/watch?v=%%'"]
    else:
        clauses = [
            "(aa.canonical_url LIKE 'https://www.youtube.com/shorts/%%' "
            "OR aa.canonical_url LIKE 'https://www.youtube.com/watch?v=%%')"
        ]
    params: list[Any] = []
    if q and q.strip():
        like_pat = f"%{q.strip()}%"
        clauses.append("(aa.title ILIKE %s OR aa.summary_generated ILIKE %s)")
        params.extend([like_pat, like_pat])
    if source and source.strip():
        clauses.append("aa.source_name = %s")
        params.append(source.strip())
    where_sql = "WHERE " + " AND ".join(clauses)

    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                aa.id,
                aa.canonical_url,
                aa.source_name,
                aa.title,
                aa.published_at,
                aa.category,
                aa.tone,
                aa.summary_generated,
                cia.impact_label,
                cia.impact_level
            FROM analyzed_articles aa
            LEFT JOIN country_impact_assessments cia
                ON cia.article_id = aa.id AND cia.country_code = 'EG'
            {where_sql}
            ORDER BY aa.published_at DESC NULLS LAST, aa.id DESC
            LIMIT %s;
            """,
            params + [limit],
        )
        rows = []
        for r in cur.fetchall():
            item = dict(r)
            url = item.get("canonical_url") or ""
            if "/shorts/" in url:
                vid_id = url.rstrip("/").split("/")[-1].split("?")[0]
                vtype = "short"
            elif "v=" in url:
                vid_id = url.split("v=")[-1].split("&")[0]
                vtype = "video"
            else:
                vid_id = ""
                vtype = "video"
            item["video_id"] = vid_id
            item["video_type"] = vtype
            item["thumbnail_url"] = f"https://i.ytimg.com/vi/{vid_id}/hqdefault.jpg" if vid_id else ""
            rows.append(item)
    return {"total": len(rows), "shorts": rows, "videos": rows}


@app.post("/api/admin/ingest-shorts")
def admin_ingest_shorts(
    limit: int = 5,
    use_whisper: bool = True,
    use_llm: bool = True,
    include_open_discovery: bool = True,
    discovery_limit: int = 3,
    include_long_videos: bool = True,
) -> dict[str, Any]:
    """Ingest latest YouTube news (Shorts + Long Videos from registered channels + open discovery)."""
    from src.youtube_collector import run_youtube_shorts_pipeline
    res = run_youtube_shorts_pipeline(
        limit_per_channel=limit,
        use_whisper_fallback=use_whisper,
        use_llm_analysis=use_llm,
        include_open_discovery=include_open_discovery,
        discovery_limit_per_query=discovery_limit,
        include_long_videos=include_long_videos,
    )
    return {"status": "success", "results": res}


@app.get("/api/telegram")
def get_telegram_news(
    q: str | None = Query(default=None),
    limit: int = Query(default=60, ge=1, le=500),
) -> dict[str, Any]:
    """Return ingested posts from the configured Telegram channels."""
    clauses = ["(aa.canonical_url LIKE 'https://t.me/%%' OR aa.source_name LIKE '%%(تليجرام)%%')"]
    params: list[Any] = []
    if q and q.strip():
        like_pat = f"%{q.strip()}%"
        clauses.append("(aa.title ILIKE %s OR aa.summary_generated ILIKE %s)")
        params.extend([like_pat, like_pat])

    where_sql = "WHERE " + " AND ".join(clauses)
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                aa.id,
                aa.canonical_url,
                aa.source_name,
                aa.title,
                aa.published_at,
                aa.category,
                aa.tone,
                aa.summary_generated,
                cia.impact_label,
                cia.impact_level
            FROM analyzed_articles aa
            LEFT JOIN country_impact_assessments cia
                ON cia.article_id = aa.id AND cia.country_code = 'EG'
            {where_sql}
            ORDER BY aa.published_at DESC NULLS LAST, aa.id DESC
            LIMIT %s;
            """,
            params + [limit],
        )
        rows = [dict(r, platform="telegram") for r in cur.fetchall()]
    return {"total": len(rows), "posts": rows}


@app.post("/api/admin/ingest-telegram")
def admin_ingest_telegram(
    limit: int = 3,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Ingest latest configured Telegram posts with Gold LLM and embeddings."""
    from src.telegram_collector import run_telegram_news_pipeline
    res = run_telegram_news_pipeline(limit_per_source=limit, use_llm_analysis=use_llm)
    return {"status": "success", "results": res}



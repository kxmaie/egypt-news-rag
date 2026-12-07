from __future__ import annotations

import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict

import pendulum
from airflow.decorators import dag, task
from airflow.models.param import Param

PROJECT_ROOT = Path("/opt/airflow/project")
if not PROJECT_ROOT.exists():
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("EGYPT_NEWS_BASE_DIR", str(PROJECT_ROOT))

CAIRO_TZ = pendulum.timezone("Africa/Cairo")

default_args = {
    "owner": "egypt-news-platform",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


@dag(
    dag_id="egypt_news_youtube_shorts",
    description="سحب وتفريغ وتحليل أخبار مقاطع YouTube Shorts المصرية كل ساعتين بتوقيت القاهرة",
    schedule="0 */2 * * *",
    start_date=pendulum.datetime(2026, 1, 1, tz=CAIRO_TZ),
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["egypt-news", "youtube-shorts", "whisper", "rag", "cairo-time"],
    params={
        "limit_per_channel": Param(
            default=5,
            type="integer",
            minimum=1,
            maximum=20,
            title="عدد المقاطع لكل قناة",
            description="عدد أحدث مقاطع YouTube Shorts المطلوب فحصها من كل قناة إخبارية.",
        ),
        "use_whisper_fallback": Param(
            default=True,
            type="boolean",
            title="تفعيل التفريغ الصوتي بـ Whisper",
            description="تنزيل الصوت وتفريغه محليًا باللغة العربية للمقاطع التي لا تتوفر لها ترجمة تلقائية.",
        ),
        "use_llm_analysis": Param(
            default=True,
            type="boolean",
            title="تفعيل التحليل الذكي بـ Qwen (Gold Layer)",
            description="توليد ملخص عربي واستخراج الكيانات والأحداث والمشكلات وتقييم الأثر لكل مقطع.",
        ),
        "include_open_discovery": Param(
            default=True,
            type="boolean",
            title="تفعيل الاكتشاف المفتوح على يوتيوب كله",
            description="البحث عن أحدث مقاطع الشورتس الإخبارية المصرية من أي قناة على يوتيوب (وليس القنوات المسجلة فقط).",
        ),
        "discovery_limit_per_query": Param(
            default=3,
            type="integer",
            minimum=0,
            maximum=15,
            title="عدد المقاطع لكل كلمة بحث في الاكتشاف المفتوح",
            description="عدد المقاطع المستكشفة لكل استعلام إخباري مصري.",
        ),
        "include_long_videos": Param(
            default=True,
            type="boolean",
            title="تضمين الفيديوهات الطويلة (النشرات والتقارير)",
            description="سحب الفيديوهات الطويلة من تبويب /videos والبحث المفتوح مع Multi-Chunking للـ RAG.",
        ),
    },
)
def egypt_news_youtube_shorts_dag():
    @task(task_id="ingest_and_analyze_youtube_shorts")
    def ingest_and_analyze_youtube_shorts(**context) -> Dict[str, Any]:
        from src.youtube_collector import run_youtube_shorts_pipeline

        dag_params = context.get("params") or {}
        limit = int(dag_params.get("limit_per_channel", 5))
        use_whisper = bool(dag_params.get("use_whisper_fallback", True))
        use_llm = bool(dag_params.get("use_llm_analysis", True))
        include_open = bool(dag_params.get("include_open_discovery", True))
        disc_limit = int(dag_params.get("discovery_limit_per_query", 3))
        include_long = bool(dag_params.get("include_long_videos", True))

        summary = run_youtube_shorts_pipeline(
            limit_per_channel=limit,
            use_whisper_fallback=use_whisper,
            use_llm_analysis=use_llm,
            include_open_discovery=include_open,
            discovery_limit_per_query=disc_limit,
            include_long_videos=include_long,
        )
        print("=" * 70)
        print("تقرير سحب وتحليل مقاطع YouTube Shorts:")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print("=" * 70)
        return summary

    ingest_and_analyze_youtube_shorts()


egypt_news_youtube_shorts_dag()

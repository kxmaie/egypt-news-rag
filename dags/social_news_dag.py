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

from src.social_collector import run_social_news_pipeline

CAIRO_TZ = pendulum.timezone("Africa/Cairo")

default_args = {
    "owner": "egypt-news-platform",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=3),
}


@dag(
    dag_id="egypt_news_social_pulse",
    description="سحب وتحليل أخبار السوشيال ميديا (تليجرام، ريديت مصر، وجوجل نيوز) كل 15 دقيقة بتوقيت القاهرة (بفارق 7 دقائق عن الاسكرابر الرئيسي)",
    schedule="7,22,37,52 * * * *",
    start_date=pendulum.datetime(2026, 1, 1, tz=CAIRO_TZ),
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["egypt-news", "telegram", "reddit", "social", "rag", "cairo-time"],
    params={
        "limit_per_source": Param(
            default=5,
            type="integer",
            minimum=1,
            maximum=25,
            title="عدد المنشورات لكل مصدر سوشيال",
            description="عدد أحدث المنشورات المطلوب سحبها من كل قناة تليجرام أو مجتمع ريديت أو خلاصة RSS.",
        ),
        "use_llm_analysis": Param(
            default=True,
            type="boolean",
            title="تفعيل التحليل الذكي بـ Qwen (Gold Layer)",
            description="توليد ملخص عربي واستخراج الكيانات والأحداث وتقييم الأثر والـ Embeddings.",
        ),
    },
)
def egypt_news_social_pulse_dag():
    @task(task_id="ingest_and_analyze_social_news")
    def ingest_and_analyze_social_news(**context) -> Dict[str, Any]:
        dag_params = context.get("params") or {}
        limit = int(dag_params.get("limit_per_source", 5))
        use_llm = bool(dag_params.get("use_llm_analysis", True))

        summary = run_social_news_pipeline(
            limit_per_source=limit,
            use_llm_analysis=use_llm,
        )
        print("=" * 70)
        print("تقرير سحب وتحليل أخبار السوشيال ميديا (Telegram + Reddit + RSS):")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print("=" * 70)
        return summary

    ingest_and_analyze_social_news()


egypt_news_social_pulse_dag()

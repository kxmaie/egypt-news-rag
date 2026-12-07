# منصة متابعة وتحليل الأخبار المصرية (Airflow + Qwen Gold + Whisper + PostgreSQL + 3D Map UI + Hybrid RAG)

منصة ذكاء إخباري متكاملة لجمع الأخبار المصرية من **المواقع الإخبارية (5 مواقع) + فيديوهات YouTube (شورتس وطويلة من 8 قنوات + اكتشاف مفتوح) + 12 قناة Telegram (عبر `t.me/s` و `Telethon MTProto`) + Google News مصر**، تنظيفها وتفريغها صوتيًا عبر **`faster-whisper`**، وتحليلها باستخدام **`Qwen 2.5 (qwen2.5:3b)`** عبر **Ollama** لاستخراج (الملخص العربي، الكيانات، الأحداث والمواقع، المشكلات الخدمية وخطورتها، وتقييم الأثر على مصر)، ثم تخزين طبقة **Gold** في **PostgreSQL (`egypt_news_gold`)** وعرضها في **واجهة خريطة مصر التفاعلية ثلاثية الأبعاد (Three.js + GSAP)** مع **مساعد ذكي (Adaptive Hybrid RAG)** موثّق بالمصادر.

---

## مؤشرات الأداء والحجم الفعلي (Production Metrics)

| المؤشر | القيمة الموثقة من قاعدة البيانات |
| :--- | :--- |
| **إجمالي الصفوف في الـ Gold Warehouse (12 جدولًا)** | **44,152+ صف (`44K+ rows`)** |
| **المقالات والمنشورات والمقاطع المحللة (`analyzed_articles`)** | **4,765+ عنصر** |
| **معدل السحب اليومي (Throughput)** | **~400 خبر/يوم** (ذروة **939 خبر/يوم**) |
| **الـ Vectorized RAG Chunks (`article_chunks`)** | **7,043+ chunk** (تغطية Embeddings **100%**) |
| **الكيانات المستخرجة (`article_entities`)** | **13,042+ إشارة** (**6,540+ كيان فريد**) |
| **الأحداث والمواقع الجغرافية** | **1,619+ حدث** عبر **27 محافظة مصرية** |
| **المشكلات الخدمية وتقييمات الأثر** | **1,507+ مشكلة** • **4,997+ تقييم أثر** • **766+ تنبيه عالي الأثر** |
| **دقة اختبار التوجيه (`tests/test_router_eval.py`)** | **43/43 PASSED (100.0%)** |
| **الالتزام بالمصادر ومنع الهلوسة (`tests/test_rag_benchmark.py`)** | **Citation Grounding 100% (24/24)** • **Guardrail 100%** • **Clean Arabic 100%** |
| **زمن الاستجابة المقاس (Measured Latency)** | **Fast-Path / SQL: p50 = 431 ms (p95 = 1.33s)** • **Local Hybrid RAG + Qwen: p50 = 11.7s (p95 = 13.3s)** |

---

## هيكلة المشروع

```text
egypt-news-rag/
├── api/
│   └── app.py                            # FastAPI Backend (خريطة مصر، الشورتس، نبض السوشيال، والـ Hybrid RAG)
├── config/
│   ├── sources.json                      # إعدادات المواقع الإخبارية (اليوم السابع، المصري اليوم، القاهرة 24، مصراوي، الشروق)
│   └── social_sources.json               # إعدادات 12 قناة تليجرام إخبارية واقتصادية، جوجل نيوز، وريديت مصر
├── dags/
│   ├── egypt_news_scraping_dag.py        # Airflow DAG رئيسي (7 مهام) يعمل كل 15 دقيقة (:00, :15, :30, :45)
│   ├── social_news_dag.py                # Airflow DAG لنبض السوشيال يعمل كل 15 دقيقة (:07, :22, :37, :52)
│   └── youtube_shorts_dag.py             # Airflow DAG لمقاطع YouTube Shorts + Whisper يعمل كل ساعتين
├── sql/
│   └── gold_schema.sql                   # مخطط قاعدة البيانات (12 جدولًا لطبقة Gold والـ RAG Chunks)
├── src/
│   ├── scraper.py                        # محرك السحب الهجين للمواقع الإخبارية (HTML + Pagination + RSS)
│   ├── youtube_collector.py              # سحب فيديوهات يوتيوب (شورتس + طويلة) + اكتشاف مفتوح + Whisper + Multi-Chunking
│   ├── social_collector.py               # سحب تليجرام (t.me/s) + جوجل نيوز + Reddit OAuth + Qwen Gold
│   ├── telegram_mtproto.py               # اكتشاف قنوات تليجرام عالميًا (Telethon MTProto) + Backfill و Real-Time Stream
│   ├── transform.py                      # تطبيع العربية، توحيد التواريخ، فلتر الحداثة والضوضاء
│   ├── storage.py                        # الكتابة الذرّية (Atomic Write)، منع التكرار، ومؤشرات جودة المصادر
│   ├── llm_analyzer.py                   # تحليل Qwen (ملخص، كيانات، أثر، أحداث، مشكلات، تأصيل الأدلة، وقفل GPU)
│   ├── gold_features.py                  # تجميع القصص (story_clusters)، النشرة اليومية، والتنبيهات الذكية
│   ├── db_loader.py                      # رفع مخرجات طبقة Gold إلى PostgreSQL
│   ├── query_router.py                   # توجيه ذكي للاستعلامات (SQL حتمي للعدادات، المحافظات، السياق المتعدد، ومنع الهلوسة)
│   ├── rag_engine.py                     # التقطيع الدلالي، Embeddings (paraphrase-multilingual)، والـ Hybrid RAG
│   └── evaluate_pipeline.py              # توليد تقرير التقييم والأداء الرسمي (evaluation_report.json)
├── tests/
│   └── test_router_eval.py               # بنشمارك التقييم الآلي للشات بوت (43 سؤالًا — 100% دقة)
├── web/
│   ├── index.html                        # واجهة خريطة مصر 3D + 8 تبويبات (بما فيها فيديوهات شورتس ونبض السوشيال) + الشات بوت
│   ├── styles.css                        # تصميم RTL متجاوب مع دعم إمكانية الوصول (Accessibility)
│   └── app.js                            # خريطة مصر 3D (Three.js + GSAP)، مشغل الشورتس المدمج، والـ SSE Streaming
├── .env.example                          # نموذج إعدادات PostgreSQL و Reddit OAuth
├── docker-compose.yaml                   # تشغيل Airflow بتوقيت القاهرة على منفذ 8085
├── requirements.txt                      # المكتبات المطلوبة (بما فيها yt-dlp و youtube-transcript-api و faster-whisper)
└── run_scraper.py                        # تشغيل السحب من التيرمنال (يدعم --include-shorts و --include-social)
```

---

## 1. مصادر البيانات (Multi-Channel Ingestion)

1. **المواقع الإخبارية (5 مواقع):** اليوم السابع، المصري اليوم، القاهرة 24، مصراوي، الشروق.
2. **فيديوهات YouTube (شورتس + تقارير طويلة):** 8 قنوات إخبارية مصرية + **اكتشاف مفتوح على يوتيوب كله** + **بحث لحظي On-Demand** في الشات بوت.
   - يستخرج الترجمة العربية الآلية (`youtube-transcript-api`)، وفي حال عدم توفرها ينزل الصوت مؤقتًا ويفرّغه محليًا عبر **`faster-whisper`** ثم يقطّع الفيديوهات الطويلة بنظام **Sliding-Window Multi-Chunking** ويحسب Ollama Embeddings.
3. **نبض السوشيال (تليجرام + جوجل نيوز + ريديت):**
   - **تليجرام (12 قناة إخبارية واقتصادية مصرية وعربية):** القاهرة الإخبارية، العربية، الحدث، الشرق أخبار، الشرق اقتصاد، صدى البلد، اليوم السابع، أخبار مصر، الصرف اليوم (الجنيه المصري)، وأسعار الحديد والذهب والعملات (مع دعم الاكتشاف التلقائي عبر `src/telegram_mtproto.py`).
   - **جوجل نيوز مصر (RSS)** + دعم **Reddit OAuth** (`r/Egypt`, `r/PersonalFinanceEgypt`).

---

## 2. معمارية قاعدة البيانات (`egypt_news_gold` — 12 جدولًا)

1. `analyzed_articles`: الجدول الرئيسي للمقالات والفيديوهات ومنشورات السوشيال المحللة (`canonical_url UNIQUE`).
2. `article_entities`: الكيانات المستخرجة (`شخص`, `مؤسسة`, `دولة`, `مكان`, `مشروع`).
3. `country_impact_assessments`: تقييم الأثر (`impact_label`, `impact_level`, `impact_scope`, `rationale`, `evidence`, `confidence_score`).
4. `article_events`: الوقائع والأحداث الفعلية (`event_title`, `event_type`, `action`, `event_status`, `event_date`, `expected_outcome`).
5. `event_locations`: المواقع الجغرافية للأحداث (موحدة على الـ 27 محافظة الرسمية).
6. `article_issues`: المشكلات والأزمات المرصودة (`sector`, `issue_type`, `severity`, `governorate_name`, `evidence`).
7. `high_impact_alerts`: التنبيهات عالية الأثر.
8. `story_clusters` & `story_cluster_articles`: تجميع القصص المشتركة عبر المصادر.
9. `daily_digests`: أرشيف النشرات اليومية التلخيصية (`JSONB`).
10. `llm_failures`: سجل أعطال التحليل لإعادة المعالجة والمراقبة.
11. `article_chunks`: الـ Chunks الدلالية ومتجهات الـ Embeddings (`FLOAT4[]`) لمحرك الـ Hybrid RAG.

---

## 3. التشغيل الموحد عبر Docker Compose (Airflow + FastAPI بضغطة واحدة)

```powershell
docker compose up -d --build
```

يشغّل أمر واحد المنظومة كاملة (بما فيها `yt-dlp` و `youtube-transcript-api` و `faster-whisper` المثبّتة مسبقًا عبر `Dockerfile.airflow` و `Dockerfile.api`):
- **واجهة المنصة والـ Hybrid RAG (FastAPI):** `http://localhost:8000` (وتوثيق Swagger على `/docs`)
- **لوحة تحكم Airflow:** `http://localhost:8085` (`admin` / `admin`)
- **الـ DAGs المجدولة تلقائيًا:**
  - **`egypt_news_dynamic_scraper`** (كل 15 دقيقة — `:00, :15, :30, :45`): سحب المواقع -> تنظيف -> تحليل Qwen -> الميزات الذكية -> PostgreSQL.
  - **`egypt_news_social_pulse`** (كل 15 دقيقة بترحيل 7 دقائق — `:07, :22, :37, :52` لمنع التزاحم على GPU): سحب وتحليل تليجرام (12 قناة) + ريديت + جوجل نيوز.
  - **`egypt_news_youtube_shorts`** (كل ساعتين): سحب 8 قنوات شورتس + تفريغ Captions/Whisper + تحليل Qwen + Embeddings.

---

## 4. تشغيل الواجهة التفاعلية ومحرك الـ Hybrid RAG

تأكد من تحميل موديلات Ollama المطلوبة:

```powershell
ollama pull qwen2.5:3b
ollama pull paraphrase-multilingual
```

ثم شغّل سيرفر FastAPI والواجهة التفاعلية:

```powershell
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

- **رابط الموقع:** `http://127.0.0.1:8000`
- **توثيق الـ API (Swagger):** `http://127.0.0.1:8000/docs`
- **أهم نقاط النهاية الجديدة:**
  - `GET /api/shorts` و `POST /api/admin/ingest-shorts`
  - `GET /api/social?platform=telegram|reddit|google_news` و `POST /api/admin/ingest-social`
  - `POST /api/rag/ask` و `POST /api/rag/ask/stream` (SSE)

---

## 5. الاختبار والتقييم

```powershell
# اختبار دقة توجيه الشات بوت ومنع الهلوسة (43 سؤالًا)
python tests/test_router_eval.py

# قياس زمن الاستجابة (p50/p95 Latency) والالتزام بالمصادر (Citation Grounding %)
python tests/test_rag_benchmark.py

# توليد تقرير تقييم الـ Pipeline الكامل
python src/evaluate_pipeline.py
```

# منصة متابعة وتحليل الأخبار المصرية (Airflow + Qwen Gold + Whisper + PostgreSQL + 3D Map UI + Hybrid RAG)

منصة ذكاء إخباري متكاملة لجمع الأخبار المصرية من **المواقع الإخبارية + قنوات Telegram العامة + فيديوهات YouTube**، وتنظيفها وتحليلها باستخدام **Qwen 2.5** عبر **Ollama** لاستخراج الملخصات والكيانات والأحداث والمشكلات والأثر، ثم تخزين طبقة **Gold** في PostgreSQL وواجهة خريطة تفاعلية مع مساعد Hybrid RAG موثق بالمصادر.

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
| **اختبار التوجيه (`tests/test_router_eval.py`)** | مجموعة محلية من 43 حالة؛ النتيجة تصف هذه الحالات فقط ولا تعني دقة عامة بنسبة 100% |
| **فحوص الشات بوت (`tests/test_rag_benchmark.py`)** | صلاحية مرجع الاستشهاد، سلوك الامتناع، ونظافة النص. صلاحية المرجع لا تقيس دعم المصدر لكل ادعاء دلاليًا. |
| **زمن الاستجابة المقاس (Measured Latency)** | **Fast-Path / SQL: p50 = 431 ms (p95 = 1.33s)** • **Local Hybrid RAG + Qwen: p50 = 11.7s (p95 = 13.3s)** |

---

## هيكلة المشروع

```text
egypt-news-rag/
├── api/
│   └── app.py                            # FastAPI Backend (خريطة مصر، الشورتس، Telegram، والـ Hybrid RAG)
├── config/
│   ├── sources.json                      # إعدادات المواقع الإخبارية (اليوم السابع، المصري اليوم، القاهرة 24، مصراوي، الشروق)
│   └── telegram_sources.json              # إعداد قنوات Telegram العامة
├── dags/
│   ├── egypt_news_scraping_dag.py        # Airflow DAG رئيسي (7 مهام) يعمل كل 15 دقيقة (:00, :15, :30, :45)
│   ├── telegram_news_dag.py              # Airflow DAG لـ Telegram كل 15 دقيقة بإزاحة 7 دقائق عن جامع المواقع
│   └── youtube_shorts_dag.py             # Airflow DAG لمقاطع YouTube Shorts + Whisper يعمل كل ساعتين
├── sql/
│   └── gold_schema.sql                   # مخطط قاعدة البيانات (12 جدولًا لطبقة Gold والـ RAG Chunks)
├── src/
│   ├── scraper.py                        # محرك السحب الهجين للمواقع الإخبارية (HTML + Pagination + RSS)
│   ├── youtube_collector.py              # سحب فيديوهات يوتيوب (شورتس + طويلة) + اكتشاف مفتوح + Whisper + Multi-Chunking
│   ├── telegram_collector.py             # جمع منشورات Telegram وتحليلها وفهرستها في Gold/RAG
│   ├── telegram_mtproto.py               # اكتشاف قنوات تليجرام عالميًا (Telethon MTProto) + Backfill و Real-Time Stream
│   ├── transform.py                      # تطبيع العربية، توحيد التواريخ، فلتر الحداثة والضوضاء
│   ├── storage.py                        # الكتابة الذرّية (Atomic Write)، منع التكرار، ومؤشرات جودة المصادر
│   ├── llm_analyzer.py                   # تحليل Qwen (ملخص، كيانات، أثر، أحداث، مشكلات، تأصيل الأدلة، وقفل GPU)
│   ├── gold_features.py                  # تجميع القصص (story_clusters)، النشرة اليومية، والتنبيهات الذكية
│   ├── db_loader.py                      # رفع مخرجات طبقة Gold إلى PostgreSQL
│   ├── query_router.py                   # توجيه ذكي للاستعلامات (SQL حتمي للعدادات، المحافظات، السياق المتعدد، ومنع الهلوسة)
│   ├── rag_engine.py                     # التقطيع الدلالي، Embeddings (paraphrase-multilingual)، والـ Hybrid RAG
│   ├── rag_evidence_assessment.py        # بوابة كفاية الأدلة وعقود الأسئلة الحساسة قبل التوليد
│   └── evaluate_pipeline.py              # توليد تقرير التقييم والأداء الرسمي (evaluation_report.json)
├── tests/
│   └── test_router_eval.py               # مجموعة تقييم محلية لتوجيه الاستعلامات (43 حالة اختبار)
├── web/
│   ├── index.html                        # واجهة خريطة مصر 3D + تبويب فيديوهات وTelegram + الشات بوت
│   ├── styles.css                        # تصميم RTL متجاوب مع دعم إمكانية الوصول (Accessibility)
│   └── app.js                            # خريطة مصر 3D (Three.js + GSAP)، مشغل الشورتس المدمج، والـ SSE Streaming
├── .env.example                          # نموذج إعدادات PostgreSQL وTelegram MTProto الاختياري
├── docker-compose.yaml                   # تشغيل Airflow بتوقيت القاهرة على منفذ 8085
├── requirements.txt                      # المكتبات المطلوبة (بما فيها yt-dlp و youtube-transcript-api و faster-whisper)
└── run_scraper.py                        # تشغيل السحب من التيرمنال (يدعم --include-shorts و --include-telegram)
```

---

## 1. مصادر البيانات (Multi-Channel Ingestion)

1. **المواقع الإخبارية (5 مواقع):** اليوم السابع، المصري اليوم، القاهرة 24، مصراوي، الشروق.
2. **البحث الإضافي بموافقة المستخدم:** عند نقص الأدلة، يسأل المساعد المستخدم قبل توسيع البحث. بعد الموافقة يستخدم محرك بحث لاكتشاف الروابط داخل نطاقات الصحف المعرفة في `config/sources.json`، ثم يجلب نص المقال الأصلي ويتحقق منه؛ كما يفحص قنوات Telegram المهيأة وفيديوهات YouTube الإخبارية ذات التفريغ النصي. نتائج البحث الخارجية وسيلة لاكتشاف الرابط فقط وليست مصدرًا للإجابة أو سجلات محفوظة في قاعدة البيانات.
   - يستخرج الترجمة العربية الآلية (`youtube-transcript-api`)، وفي حال عدم توفرها ينزل الصوت مؤقتًا ويفرّغه محليًا عبر **`faster-whisper`** ثم يقطّع الفيديوهات الطويلة بنظام **Sliding-Window Multi-Chunking** ويحسب Ollama Embeddings.
3. **Telegram:** يجمع النظام المنشورات العامة من القنوات المحددة في config/telegram_sources.json، ويحلل الجديد ويضيفه إلى قاعدة Gold وفهرس RAG.
## 2. معمارية قاعدة البيانات (`egypt_news_gold` — 12 جدولًا)

1. `analyzed_articles`: الجدول الرئيسي للمقالات والفيديوهات ومنشورات Telegram المحللة (`canonical_url UNIQUE`).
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
  - **egypt_news_telegram** (كل 15 دقيقة — :07, :22, :37, :52): سحب وتحليل قنوات Telegram بإزاحة 7 دقائق عن جامع المواقع لتقليل الضغط والتزاحم. قفل GPU ينسق استدعاءات النماذج المحلية.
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
  - GET /api/telegram و POST /api/admin/ingest-telegram
  - `POST /api/rag/ask` و `POST /api/rag/ask/stream` (SSE)

---

## 5. الاختبار والتقييم

### بوابة كفاية الأدلة وعقود الأسئلة

قبل إرسال السياق إلى نموذج الإجابة، يراجع `src/rag_evidence_assessment.py` صلاحية الرابط والعنوان وطول الدليل، وتوافق المكان وتاريخ النشر وموضوع السؤال. أسئلة الأشخاص تشترط ظهور الاسم المطلوب في النص؛ ولا تعرض النتائج المشابهة دلاليًا عن شخص آخر كبدائل. أسئلة المقارنة أو التي تطلب أكثر من مصدر لا تمر للتوليد إلا بعد توافر الحد الأدنى المطلوب؛ وإذا فشل أرشيف الأخبار، يحاول النظام بحثًا مباشرًا محدودًا في مواقع الصحف المهيأة والقنوات الموثوقة ثم يعيد تقييم الأدلة.

أسئلة الأسعار والطقس لها عقود أكثر تحفظًا: السعر يحتاج نصًا يذكر السلعة والقيمة والوحدة/العملة مع تاريخ نشر مناسب، والطقس يحتاج تقريرًا حديثًا يربط توقعات الطقس بجهة الأرصاد. عند غياب دليل يطابق العقد، يمتنع النظام بدل نقل سعر أو توقع قديم على أنه حالي. الإجابات لهذه العقود تُبنى من جمل مقتبسة من الدليل المقبول، ويظهر ملخص التقييم في `evidence_assessment` ضمن رد الـ API وحدث SSE النهائي.

هذه البوابة فحوص قواعدية قابلة للمراجعة وليست حكمًا دلاليًا كاملًا على كل ادعاء؛ لذلك تظل جودة المصدر وتغطية البيانات عاملين مؤثرين.

```powershell
# اختبار دقة توجيه الشات بوت ومنع الهلوسة (43 سؤالًا)
python tests/test_router_eval.py

# قياس زمن الاستجابة وصلاحية مراجع الاستشهاد (لا يقيس دعم الادعاءات دلاليًا)
python tests/test_rag_benchmark.py

# توليد تقرير تقييم الـ Pipeline الكامل
python src/evaluate_pipeline.py
```

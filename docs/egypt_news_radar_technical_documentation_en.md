# EGYPT NEWS RADAR

## Technical Architecture, Data Pipelines, and RAG Implementation

Detailed English implementation guide grounded in the repository. **YouTube collection includes Shorts and regular long-form videos.** Several file, DAG, route, and function identifiers retain the historical word “shorts”; those names do not define the complete behavior.

> Important distinction: the collector can discover videos up to 60 minutes, while local faster-whisper audio fallback skips videos longer than 8 minutes. Longer videos can still be collected and may have captions. Collection does not guarantee transcript availability.

## 1. Executive overview

Egypt News Radar is a local-first news intelligence platform. It collects articles from configured Egyptian publishers, posts from explicitly configured public Telegram channels, and news videos from YouTube. It normalizes and enriches the records, stores structured data in PostgreSQL, and provides a geographic dashboard and an Arabic, source-grounded chat interface.

This is a multi-stage data platform, not only a chatbot:

```text
Sources → collection → extraction/normalization → structured analysis
        → PostgreSQL Gold → chunks/embeddings → dashboard and RAG
```

At query time, deterministic SQL handles counts and exact filters. Hybrid retrieval helps find relevant content. An evidence assessment layer decides whether the retrieved records adequately answer the question before the language model generates a response. If local records are insufficient, the user may approve a bounded wider search.

Accuracy depends on data coverage, correct dates and geography, retrieval quality, evidence sufficiency, answer generation, and visible citations. Embedding similarity alone does not establish truth.

## 2. Scope and system boundaries

### Included

- Newspaper sources configured in `config/sources.json` (the README currently lists five publisher sites).
- Public Telegram posts from channels explicitly configured in `config/telegram_sources.json`. Optional Telethon/MTProto functionality requires credentials and explicit configuration.
- YouTube videos from configured news channels and enabled discovery, including Shorts and regular videos.
- Gold records for articles, entities, impact assessments, events, locations, issues, alerts, story clusters, digests, failures, and retrieval chunks.
- FastAPI endpoints and an Arabic RTL dashboard with map, article/social/video views, timelines, and streaming RAG chat.
- Consent-gated on-demand discovery when stored evidence does not meet the question requirements.

### Boundaries

The platform is not a complete index of all Egyptian media or every social post/video. Search engines discover candidate links; they are not the cited source. Model-generated summaries and classifications are interpretations, not independent verification. Counts depend on the chosen table, date field, timezone, and filters. A high retrieval score is not proof that an article answers the question.

## 3. Technology choices and trade-offs

| Technology | Role and reason | Trade-off |
|---|---|---|
| Python | Scraping, normalization, analysis, retrieval and API; broad data/NLP ecosystem | CPU-heavy work needs concurrency controls |
| Apache Airflow | Recurring DAG schedules, retries, task history and monitoring UI | More services and overhead than cron |
| FastAPI | Typed HTTP API, OpenAPI docs and SSE streaming | Long model work must not block API workers |
| PostgreSQL | Relational Gold warehouse, joins, aggregation, metadata and text search | FLOAT4[] vectors alone do not provide pgvector ANN indexing |
| Ollama + Qwen 2.5 | Local structured analysis and answer generation | Quality and speed depend on model, hardware and GPU contention |
| Multilingual embeddings | Semantic matching across Arabic paraphrases | Similarity can retrieve a wrong person, place, date or event |
| yt-dlp + transcript API | YouTube metadata/search discovery and caption access | Upstream changes, rate limits and transcript availability affect reliability |
| faster-whisper | Local Arabic audio-transcription fallback | CPU fallback skips audio longer than 480 seconds |
| Three.js + GSAP | Interactive Egypt map and interface motion | Client-side complexity and device performance matter |
| HTML/RSS extraction | Direct publisher content extraction | Site markup and anti-bot behavior require maintenance |

SQL is used for exact counts because a language model should not estimate database totals. PostgreSQL provides relational filters; lexical search handles exact terms; embeddings help with paraphrases. The model is reserved for synthesis after evidence checks. The current FLOAT4[] representation avoids requiring a database extension everywhere, but large similarity scans may become a bottleneck; consider pgvector only after measuring latency and corpus size.

## 4. Architecture

### Ingestion flow

```text
Publisher pages/RSS     Configured Telegram     YouTube channels + discovery
        |                       |                         |
        v                       v                         v
Extract + normalize      Clean posts          Metadata + captions/transcript
        \_______________________|_________________________/
                                v
                    Deduplicate and analyze (Qwen)
                                v
            PostgreSQL Gold: articles + structured facts
                                v
             Context-rich chunks + multilingual vectors
                                v
                   FastAPI APIs and dashboard
```

### Chat request flow

```text
Question/history → intent router → SQL fast path OR RAG plan
                                     ↓
                     metadata + lexical + vector candidates
                                     ↓
                      evidence assessment / sufficiency gate
                   ↙ insufficient                 sufficient ↘
       abstain or ask approval                    Qwen answer
                   ↓                              + citation checks
       bounded on-demand search                          ↓
                   └──── reassess evidence → sources + quotes
```

The on-demand branch rejoins the same evidence checks. Consent authorizes expanded search; it does not authorize weaker evidence standards.

## 5. Collection pipelines and schedules

### Publisher articles

Read enabled sources from `config/sources.json` → discover listing/feed links → fetch publisher pages → extract title, body, URL, source and publication date → clean boilerplate and normalize Arabic/date forms → deduplicate → analyze new or changed content → persist and synchronize chunks. Different publishers use different templates, so extraction is source-specific and requires maintenance.

### Telegram

Fetch new posts from configured public channels → normalize and deduplicate → analyze → store and index. This is configured-channel ingestion, not unrestricted Telegram crawling. Optional MTProto collection requires credentials.

| DAG | Schedule | Function |
|---|---|---|
| `egypt_news_dynamic_scraper` | `*/15 * * * *` | Publisher ingestion at minutes 00, 15, 30 and 45 |
| `egypt_news_telegram` | `7,22,37,52 * * * *` | Telegram every 15 minutes, offset by seven minutes |
| `egypt_news_youtube_shorts` | `0 */2 * * *` | Video ingestion every two hours; legacy DAG name, long videos enabled by default |

Confirm Airflow timezone before interpreting cron times as local time. A configured schedule does not prove a run succeeded; inspect task logs and per-source outcomes.

## 6. YouTube: Shorts and regular videos

The collector supports both video types. Configured channel entries historically point to `/shorts` tabs; with `include_long_videos=True`, the code also inspects the corresponding `/videos` tab. Open discovery has Shorts-oriented searches plus separate general news-video queries. The DAG parameter `include_long_videos` defaults to true.

| Video type | Discovery/classification | Default duration boundary |
|---|---|---|
| Short-form | Shorts tab/search; classified `short` at duration ≤75 seconds | Open short discovery maximum: 75 seconds |
| Regular video | Channel `/videos` tab and separate news searches | Open long-video discovery maximum: 3,600 seconds (60 minutes) |
| Active livestream | Metadata identifies a current broadcast | Active streams are skipped; unknown duration is handled cautiously |

### Transcript lifecycle and limits

1. Collect video ID, channel, title, date, duration, thumbnail, canonical URL and video type.
2. Try available captions, preferring Arabic/Arabic-Egyptian where available, then supported alternatives.
3. If captions are absent, optionally download audio temporarily and use local faster-whisper.
4. Clean transcript text and channel boilerplate.
5. Split long transcripts into overlapping windows for analysis and retrieval.

The local Whisper fallback uses `MAX_WHISPER_DURATION_SEC=480` (8 minutes) as a CPU safety cap. This is independent from the 60-minute discovery cap. A 45-minute video can be discovered and stored, and may have usable captions, but Whisper will skip transcribing its audio under the current cap. Transcript availability determines whether detailed content can support a chat answer.

Title/description-only metadata is not equivalent to a transcript. UI and RAG should distinguish transcript-backed evidence from metadata-only records. Cite the canonical video URL, not search-result snippets. DAG, route and helper names containing “shorts” are legacy identifiers, not a Shorts-only guarantee.

## 7. Enrichment and Gold warehouse

`src/llm_analyzer.py` produces structured analysis such as summaries, entities, impacts, events and issues. `src/db_loader.py` persists those outputs. Source URL and provenance remain essential; generated fields are not a substitute for the original record.

| Table/group | Purpose | Caution |
|---|---|---|
| `analyzed_articles` | Canonical article/video/post record | `published_at` is publication time, not event time |
| `article_entities` | People, institutions, countries, locations, projects | Spelling variation can reduce exact matches |
| `country_impact_assessments` | Impact label/level/scope/rationale/evidence | Model-derived and threshold-sensitive |
| `article_events`, `event_locations` | Event status/date and geography | One article can mention several places/dates |
| `article_issues` | Sector, severity, location and evidence | Sector mention does not prove a verified service failure |
| `high_impact_alerts` | Ranked alert records | Heuristic ranking needs monitoring |
| `story_clusters`, `story_cluster_articles` | Cross-publisher story relationships | May merge unrelated events or split one event |
| `daily_digests` | Stored daily summaries | Date/timezone semantics must be consistent |
| `llm_failures` | Failed analysis diagnostics | Do not expose raw errors publicly |
| `article_chunks` | Retrieval text, metadata and vector arrays | Missing/stale embeddings need synchronization |

Upserts and canonical URLs support idempotency. If article text changes, related chunks must refresh and stale embeddings must be recomputed. Monitor duplicate identities, failed analyses and NULL vectors.

## 8. Chunking and embeddings

News chunks are context-enriched rather than arbitrary character splits. An article chunk can combine category, publisher, publication date, entities, title, summary and impact evidence. Separate event/issue chunks can preserve distinct facts. Long transcripts use sliding windows so specific details remain retrievable. Every chunk should remain traceable to its source record and canonical URL.

The documented default multilingual embedding model is `paraphrase-multilingual`. Query and chunk vectors must use compatible model and dimensions. PostgreSQL stores vectors as FLOAT4 arrays. Incremental sync avoids recomputing unchanged records. Changing embedding model requires re-embedding the corpus; vectors from incompatible models cannot safely be mixed.

## 9. Chat request lifecycle

1. FastAPI validates question and optional conversation history; `/api/rag/ask/stream` returns Server-Sent Events.
2. Arabic normalization and query routing identify greeting, count, date, location, entity, comparison, price/weather or general news intent.
3. Follow-up context may retain topic/location while updating the date, such as “and yesterday?”.
4. Count/statistics intent uses deterministic SQL, never semantic top results.
5. Content intent creates filters for entity, city/governorate, category, date range, source count and same-event requirement.
6. Retrieval gathers bounded candidates using SQL filters/ranking, lexical match and vector similarity.
7. Evidence assessment checks URL/title, topic, entity, geography, date, source diversity and specialized requirements.
8. Insufficient evidence leads to abstention or a user request to search more widely.
9. After approval, bounded discovery runs and its candidates are assessed again.
10. Accepted context goes to Qwen; citation indices are validated and quotes are extracted verbatim from source text by Python.
11. Return answer with sources, dates and excerpts, or clearly state that evidence is insufficient.

For counts, resolve relative dates in `Africa/Cairo`, return the resolved calendar date, and use the same SQL predicate for total and grouped categories. “All time”, “today” and “yesterday” are distinct scopes; date and filters must be included in cache keys.

## 10. Hybrid retrieval and evidence gates

The documented score blend is:

```text
hybrid_score = 0.70 × normalized_vector_similarity
             + 0.30 × normalized_lexical_score
```

Metadata filters and SQL candidate pre-ranking happen before or alongside the final blend; the 70/30 formula does not replace them. PostgreSQL full-text ranking can prioritize lexical candidates and bound the pool. Vector comparison helps match paraphrases such as “غلاء المعيشة” and “ارتفاع الأسعار”. The score is a ranking signal, not a probability of correctness. It can still retrieve an old article, wrong city or different person.

`src/rag_evidence_assessment.py` adds rule-based contracts. Person questions require explicit name evidence; location-specific questions require topic and place fit; date questions check the requested period; comparisons require distinct outlets; same-accident questions require event-level match rather than a shared province. Price questions require the right subject, number, unit/currency and date. Weather needs recent forecast evidence tied to an official meteorology source. Missing evidence should produce abstention rather than a guessed answer.

The answer prompt restricts Qwen to supplied evidence. Citation indices are validated; quotes are extracted directly from the source. This prevents fabricated quote text, but citation validity alone does not prove every generated claim is entailed. Claim-level evaluation remains a quality gap.

## 11. Consent-gated on-demand discovery

When local evidence is inadequate, the UI can ask “continue searching?”. After approval, publisher discovery searches only enabled domains in `config/sources.json`; a search engine is only a discovery relay. The application fetches the original publisher page, deduplicates candidates, and rejects unapproved hosts, short pages and weak topic matches. Configured Telegram and trusted YouTube paths can add candidates where enabled. Transcript-backed YouTube content is stronger evidence than title-only metadata. All candidates pass through the evidence assessment before answer generation.

Fresh candidates may be ephemeral and are not automatically assumed to be stored in PostgreSQL. If nothing passes the gate, say evidence is insufficient. Nearby results, if shown, must be labeled related/unconfirmed. Search is bounded by timeouts, allowlists and candidate caps; do not keep searching until something vaguely related appears. User consent authorizes a wider search, not weaker truth requirements.

## 12. API and web application

| Endpoint family | Purpose |
|---|---|
| `/api/overview`, `/api/high-impact` | Dashboard summary and alerts |
| `/api/governorates`, `/api/governorates/{gov}` | Geographic summaries and local records |
| `/api/clusters` | Cross-source story groups |
| `/api/data-quality` | Source health and completeness indicators |
| `/api/issues`, `/api/events`, `/api/events/{id}` | Issue data and event timelines/details |
| `/api/entities/top`, `/api/entities/{entity}/articles` | Entity discovery and coverage |
| `/api/articles` | Filtered archive |
| `/api/rag/ask`, `/api/rag/ask/stream` | Standard and streaming chat |
| `/api/rag/sync` | Chunk/embedding synchronization where enabled |
| `/api/youtube`, `/api/shorts` | Video data; “shorts” naming may be legacy |
| `/api/admin/ingest-shorts` | Manual video-ingest route; legacy name |
| `/api/telegram`, `/api/admin/ingest-telegram` | Telegram view/manual ingestion |
| `/api/personalized-feed` | Feed filtered by client preferences |

Check `api/app.py` and the running `/docs` OpenAPI UI for exact schemas. Frontend files are `web/index.html`, `web/app.js`, and `web/styles.css`. The RTL dashboard combines a Three.js Egypt map, timelines, story clusters, archive, YouTube/Telegram views, theme support and streaming chat. Keep publication date distinct from event date. Video views should disclose whether transcript evidence exists.

## 13. Runtime and configuration

README describes Docker Compose startup and local API/UI on port 8000 and Airflow on 8085. Confirm actual service settings in `docker-compose.yaml` and local environment files; example credentials are not safe deployment credentials.

```powershell
ollama pull qwen2.5:3b
ollama pull paraphrase-multilingual
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000 --reload
docker compose up -d --build
```

| Configuration | Location | Guidance |
|---|---|---|
| Publishers/allowlist | `config/sources.json` | Maintain enabled domains and scraper config |
| Telegram | `config/telegram_sources.json` | Explicit channels; protect session credentials |
| Database | Environment / `.env.example` | Do not commit production connection strings |
| Models | Ollama/environment defaults | Match model names and vector dimensions |
| Whisper | `WHISPER_MODEL_SIZE` | CPU model affects speed; fallback cap is 480 seconds |
| Video DAG | `include_long_videos` | Defaults true; keep discovery bounded |

Local model calls may be serialized by a GPU lock. This avoids collisions but can limit throughput when chat and Airflow run at the same time.

## 14. Reliability, monitoring and recovery

Monitor Airflow outcomes per task/source, `llm_failures`, `/api/data-quality`, duplicate canonical URLs, missing bodies/dates, stale chunks and NULL embeddings. Measure routing, SQL, embedding, ranking, evidence assessment and generation latency separately. Distinguish database/schema mismatch, missing model, GPU contention, publisher markup change, YouTube metadata failure, unavailable captions, Whisper cap skip and network timeout.

Recovery sequence: inspect Airflow task logs → check PostgreSQL connectivity/schema → check Ollama/model/hardware → distinguish YouTube metadata from transcript failure → inspect actual SQL table aliases/columns → retry the smallest safe incremental operation → verify record URL and embedding state.

If counts are wrong, check Cairo date resolution, date field, filters, duplicates and timezone conversion. Compare total and grouped values using identical predicates. If an answer is irrelevant, inspect router output, candidate scores, evidence-gate reasons, source text and each claim’s citation.

## 15. Limitations and priorities

| Area | Current limitation | Useful next step |
|---|---|---|
| YouTube naming | DAG/routes retain “shorts” although long videos are supported | Rename with compatibility aliases and clear UI labels |
| Transcription | Whisper skips >8 minutes; captions may be absent | Track transcript status; evaluate bounded long-audio support |
| Vector scaling | FLOAT4[] has no native approximate index | Benchmark, then consider pgvector if justified |
| Evidence | Rules do not prove full semantic entailment | Add claim-level evaluation and reviewed QA examples |
| Coverage | Only configured sources are collected | Measure freshness and gaps; expand deliberately |
| Date semantics | Event and publication dates can be confused | Show resolved date type/filter in API and UI |
| On-demand | Search pages and publisher markup can change | Preserve allowlists, limits, logging and abstention |
| Local inference | Chat and ingestion contend for hardware | Measure lock waits and plan capacity from observed load |

## 16. Operator runbook

### If counts are wrong
1. Confirm the resolved local date and Africa/Cairo boundary.
2. Check table, date field and filters.
3. Compare total and grouped counts using the same predicate.
4. Inspect duplicate URLs, missing dates and timezone conversion.
5. Verify the chatbot did not reuse an all-time overview value.

### If an answer is irrelevant
1. Inspect router intent, entity, location and date extraction.
2. Inspect candidate filters plus lexical/vector components.
3. Read evidence-gate acceptance and rejection reasons.
4. Verify on-demand approval, configured source host and fetched article/transcript text.
5. Compare every answer claim with its cited chunk.

### If YouTube records are missing
1. Check `include_long_videos` and `/videos` tab discovery.
2. Review duration/date filters and active-live exclusions.
3. Separate metadata retrieval from caption availability.
4. Check Whisper model and the 480-second cap.
5. Confirm that API/UI does not filter to Shorts only.

## Appendix A. Key files

| Path | Responsibility |
|---|---|
| `api/app.py` | FastAPI routes and streaming |
| `src/query_router.py` | Intent, date/geography/statistics routing |
| `src/rag_engine.py` | Hybrid retrieval, chunk sync, generation and citations |
| `src/rag_evidence_assessment.py` | Evidence gates and question contracts |
| `src/on_demand_search.py` | Allowlisted publisher discovery and extraction |
| `src/youtube_collector.py` | Video discovery, transcripts, Whisper and ingestion |
| `src/telegram_collector.py` | Configured Telegram collection |
| `src/scraper.py` | Publisher extraction |
| `src/llm_analyzer.py` | Structured analysis and summaries |
| `src/db_loader.py` | PostgreSQL persistence |
| `src/gold_features.py` | Clustering, digests and impact features |
| `sql/gold_schema.sql` | Database schema and indexes |
| `dags/*.py` | Scheduled publisher, Telegram and YouTube pipelines |
| `web/index.html`, `app.js`, `styles.css` | Dashboard and browser client |

## Appendix B. Glossary

- **Gold layer:** normalized and enriched records for analytics/retrieval.
- **Chunk:** traceable text unit indexed for retrieval; can be article, event, issue or transcript window.
- **Embedding:** numeric representation for semantic text comparison.
- **Hybrid retrieval:** metadata filtering plus lexical and vector ranking.
- **Evidence gate:** rule checks that decide whether retrieved sources meet the question requirements.
- **On-demand discovery:** bounded, user-approved live search when the local archive is insufficient.
- **Publication date:** when the publisher published the item.
- **Event date:** when the described event occurred, if extracted.
- **SSE:** Server-Sent Events used for incremental chat output.
- **Shorts:** collector classification at duration ≤75 seconds.
- **Long-form video:** regular video; open discovery defaults to a 60-minute cap.

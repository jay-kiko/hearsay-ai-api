# hearsay.ai backend

FastAPI backend that measures whether a brand actually gets mentioned when
AI models answer real buyer questions — "AI visibility" research. No
accounts: access is gated by single/multi-use codes instead, and one
server-held Anthropic key funds every request.

## Architecture at a glance

- **No accounts, no persistent user data.** Access codes (`app/code_store.py`,
  SQLite) gate usage instead of logins. Analysis jobs live in an in-memory
  store (`app/job_store.py`) with a TTL — nothing is kept once a job expires.
- **Three-tier model split** (`app/config.py`, details in `CLAUDE.md`):
  `ANTHROPIC_QUALITY_MODEL` for generative steps whose content *is* the
  result (persona/prompt/category generation, insights — few calls per job);
  `ANTHROPIC_MODEL` for the buyer-persona "answer" call (the signal being
  measured) plus judgement calls (brand detection, grounding research,
  source classification); `ANTHROPIC_FAST_MODEL` for mechanical extraction
  only (sentiment, relevance filtering).
- **Brand detection is grounded, not guessed.** `/api/detect` runs a real
  `web_search` pass before extracting structured output — a lone
  memory-only call confidently misidentifies smaller or ambiguous brands
  (confirmed live: a real brand name got mapped to a same-named but
  unrelated company with zero warning signal).
- **The "answer" call never sees the brand.** It's deliberately blind to
  brand identity and to the fact that this is a test — it only sees the
  buyer question plus brand-agnostic context (`buyerContext`, `market`).
  That's what makes a mention "organic" rather than prompted.

## Quick start

```bash
cp .env.example .env        # fill in ANTHROPIC_API_KEY
docker compose up --build
curl http://localhost:8001/health
```

Mint yourself an access code before calling anything else:

```bash
docker compose exec api python -m app.scripts.mint_codes 1 5   # 1 code, 5 uses
```

## API reference

All POST bodies are camelCase JSON. Endpoints marked **(throttled)** share
one pre-spend call budget per access code (`MAX_PROMPT_CALLS_PER_CODE`,
default 10) — see [Access codes](#access-codes) below.

| Method & path | Purpose |
|---|---|
| `GET /health` | Liveness check. |
| `GET /api/access/status?code=` | Cheap, unthrottled check of whether a code is `valid` / `exhausted` / `revoked` / `unknown` — no AI call, no auth needed. |
| `POST /api/detect` **(throttled)** | Free-text query → `{ brand, industry, competitors, buyerContext, brandSummary }`. Two-stage: real web search, then structured extraction. Competitors come back as `{ name, matchNames }` — see [Competitor matching](#competitor-matching). |
| `POST /api/categories` **(throttled)** | Given a confirmed brand, suggests 4-6 specific category facets (e.g. "Sensitive Skin" within "Skincare"), each with its own correctly-scoped `buyerContext` — picking one narrows generation instead of testing the whole broad industry. |
| `POST /api/generate-personas` **(throttled)** | Generates buyer personas for a brand/industry/competitor set. Not hardcoded to B2B software — framing follows whatever `buyerContext` actually describes. |
| `POST /api/prompts` **(throttled, not consumed)** | Writes realistic buyer-research questions per persona. Every prompt is required to be phrased so a helpful answer would *name* a brand — purely educational questions with no recommendation angle are rejected by the generation prompt itself. Pass `categories` (a list of `{ name, buyerContext }`, from `/api/categories`) to fan out generation across every category picked instead of just one — each persona's prompt list is the concatenation across all of them. Selecting N categories costs N throttle calls, not 1. |
| `POST /api/prompts/seed` **(throttled, not consumed)** | Given one user-written `seedPrompt`, adapts it into each persona's own voice/pains/criteria — one adapted prompt per persona back, not a fresh batch. |
| `POST /api/analysis` | Spends one use of the access code, kicks off a job, returns `{ jobId }` immediately — the actual work happens after the response is sent. |
| `GET /api/analysis/{jobId}/stream` | SSE: one `persona` event per completed persona, then one `complete` event with the full result. |
| `GET /api/analysis/{jobId}` | Polling fallback — same shape as the SSE `complete` payload, for reconnects. |
| `GET /api/analysis/{jobId}/answers?persona={id}` | Every answer to one persona's prompts, with its text. The result carries only the shown answer per prompt; the others are loaded on request. |
| `POST /admin/codes?count=&uses=` | Mint codes over HTTP. Disabled (503) unless `ADMIN_SECRET` is set. |
| `GET /admin/codes` | List all codes and their state. |
| `DELETE /admin/codes/{code}` | Soft-revoke — code stays in the table (audit trail), becomes permanently unusable. |

## Access codes

Gate usage without accounts (`app/code_store.py`, SQLite-backed):

- **Multi-use**: minted with `uses = N`; each `/api/analysis` call spends
  exactly one use, atomically (`UPDATE ... WHERE uses_remaining > 0`).
- **Shared pre-spend throttle**: `/api/detect`, `/api/categories`,
  `/api/generate-personas`, and `/api/prompts` all draw from one counter per
  code (`MAX_PROMPT_CALLS_PER_CODE`) — they're billed AI calls that happen
  *before* a code is actually redeemed, so without a cap a code could be
  hammered for free generation forever.
- **Guessing is throttled**: failed code lookups (and wrong admin secrets)
  are counted per client IP and globally (`CODE_FAILURES_PER_IP`,
  `CODE_FAILURES_GLOBAL`); past either limit lookups get 429 *before* the
  code is checked. Set `FORWARDED_ALLOW_IPS` behind a proxy so client IPs are real.
- **A job that delivers nothing gives its use back** (all personas failed, or
  the process restarted mid-job — unfinished redemptions are refunded at startup).
- **The throttle resets on every successful redemption**, not just once per
  code's lifetime — otherwise heavy iteration during one real use could
  starve every other use of the same multi-use code before they even start.
- **Revoke is soft-delete**: `DELETE /admin/codes/{code}` marks a code
  unusable everywhere but keeps its row and redemption history.

Mint via CLI (no `ADMIN_SECRET` needed):

```bash
docker compose exec api python -m app.scripts.mint_codes <count> <uses>
```

## Competitor matching

Competitors aren't plain strings — `{ name, matchNames }`. `name` is what's
shown to the user (can stay descriptive, e.g. `"PVH (parent of Tommy
Hilfiger and Calvin Klein)"`); `matchNames` is every real-world alias that
should count as a mention of that competitor. A holding company is almost
always mentioned by a sub-brand's name, not its own — matching only the
literal display name misses nearly every real mention (confirmed live: zero
matches against an answer that named both sub-brands explicitly).

Mention detection (`app/services/scoring.py`) also strips common corporate
suffixes (Inc., Corp., Ltd., LLC, Group, Holdings, ...) before matching, so
`"Tapestry, Inc."` still matches a bare `"Tapestry"` mention with no alias
configured at all.

Every prompt actually run for a persona (not just the highest-scoring
"representative" one) is checked for mentions — `PersonaResult.exchanges`
carries every individual prompt/answer pair, and Share-of-Voice counting
(`app/services/aggregation.py`) looks across all of them, not just the one
that happens to be shown by default.

## Visibility scoring

Fully deterministic, no extra AI call (`app/services/scoring.py`):

```
rank_score = max(0, 100 - (rank - 1) × 20)     # rank 1→100, 2→80, 3→60, ...
multiplier = {Positive: 1.0, Neutral: 0.7, Negative: 0.35}
score       = round(rank_score × multiplier), clamped 0-100
not mentioned → always 0
```

A persona's own score is the average across all its prompts; the overview's
`visibilityScore` is the average across all personas' (already-averaged)
scores — not a flat average across every raw prompt.

Each persona result also carries a deterministic `opportunity` classification
(`Defend` / `Grow` / `High` / `Critical Gap`) off that same `vis` score —
not mentioned at all is always `Critical Gap` regardless of how the other
personas are doing.

`Product.share` (`app/services/aggregation.py`) is a product's slice of *all*
product mentions across every persona — `count / sum(every product's count)`
— not its mention rate across personas (`count / personaCount`), which would
let every product's share be counted independently against the same
denominator and sum to well over 100% whenever more than one product got
mentioned per persona.

## Score breakdown, competitor diagnosis, opportunities, and radar

`AnalysisComplete` also carries four richer views on the same run, split by
how they're produced:

- **`scoreBreakdown`** (`aggregation.build_score_breakdown`) — six
  deterministic sub-scores behind the single `visibilityScore` (Presence,
  Share of Voice, Recommendation Strength, Ranking, Sentiment, Source
  Authority), each with a plain-language note. No extra AI call.
- **`competitorDiagnosis`**, **`opportunities`**, and **`radar`**
  (`app/services/insights_gen.py`) — one combined structured call per job,
  reasoning over every persona's exchanges, share of voice, and cited
  sources. Bundled into a single call since all three need the same
  evidence. `radar`'s dimensions are chosen by the model to fit the brand's
  actual category and buyer context (never hardcoded software axes like
  "Technical"/"Enterprise" unless the brand genuinely is enterprise
  software) — this is a judgment call, not something deterministic math or
  search grounding alone can produce. Fails open (empty diagnosis/
  opportunities/radar) on any error, same posture as `run_grounding` — one
  bad call never sinks a job whose persona results already succeeded.

## Source intel

Sources are found the way a buyer finds them, never by looking the brand up
(`app/services/grounding.py`):

- **Two brand-free searches per persona, 20 to 30 sites.** Each of a persona's
  first two buyer questions (rotating through its prompts) is searched in its
  own call, in its own wording — no brand, competitor, industry label or brand
  summary is in the request. If fewer than 20 usable sites survive filtering,
  each persona's next question is searched once more; at most 30 sites are
  checked (most-surfaced first), and up to 15 bot-blocked pages are read
  through `web_fetch`. Every search the model actually ran is returned in
  `Sources.queries` with the persona it came from; any search that named the
  brand or a competitor anyway is marked `dropped` and its results discarded.
  Searching *for* the brand made nearly every source "Visible" by construction.
- **Relevance is judged on the category, not the brand.** The filter sees the
  questions and page titles only, never the brand/competitor names.
- **Exclusion.** Domains built around the brand or a competitor name (or any
  alias, including through translate/cache/archive wrappers) are dropped
  deterministically; the enrichment call then classifies `origin` (independent /
  owned / competitor / affiliate) and only `independent` ones are shown.
- **A source is a page**, link-checked: 404/410, connection errors and deep links
  that redirect to the homepage are dead.
- **Origin must be verified.** If the origin call fails, no sources are shown
  (with a `coverageNote`) rather than unverified ones — booking/deal sites don't
  carry the brand's name, so the deterministic filter alone can't catch them.
- **Everything shown as fact is measured on the linked page only**, with the
  same matcher as persona mention detection, on its text where readable plus
  title / quoted passages / URL slug: `mentions` and `visibility` (Visible 2+, Weak 1, Not
  visible 0) for the brand, `competitorMentions` per rival, `personas` = whose
  question surfaced the page, and `gap` for not-visible sources —
  `competitor-owned` (rivals named there) or `open`. Source Authority uses the
  same `mentions`, so badge and score can't disagree.
- `influence` is reach ("High reach · 3 of 4 buyer questions") and the sitelist
  `score` is the same share — not "AI influence", which nothing here observes.
  `cited` / `Publisher.mentions` are distinct pages found on the domain.
- With no sources, Source Authority is left out of the headline score rather
  than counted as 0.
- The page fetcher refuses any URL or redirect hop that is, or resolves to, a
  non-public address.
- `keywords` and `Publisher.type` remain model inference.
- `coverageNote` is set when a persona's question went unsearched or fewer than
  3 sources came back.

Cost: about $0.09 per run on Haiku with one search per persona (4 searches,
measured); two per persona plus the larger site cap is estimated at about
$0.20 on Haiku and $0.35 on the standard tier for 4 personas, more when the
top-up round runs. Measured stability (same
inputs, two runs): 70% domain overlap for two gold cases, 9% for one where the
model shortened the questions into keyword searches — search results are
inherently noisy, so treat a single run's list as a sample.

## Singapore programmatic inventory

**On by default** (`SITELIST_INVENTORY=false` to turn the sitelist overlay off).
Actions' "Where to show up" media plan reads the inventory directly for
Singapore runs either way. Other markets get the ads.txt tiers below and an
`inventoryNote` saying rates cover Singapore only.

A surfaced site outside the inventory is checked against its own `ads.txt`
(`app/services/ads_txt.py`): the public file listing the ad systems allowed
to sell its space. One that lists sellers is shown as "Sold programmatically"
with those sellers and no rates; no file is "not sold programmatically"; a
file we couldn't read (blocked, timed out) is "couldn't check". The fetch
runs alongside the page reads through the same public-address checks, with
no model call. On past Singapore runs, 7 of 11 running blogs listed sellers
(0 were in the CSV); 0 of 13 B2B software sites did.

"Where to show up" also lists up to 6 **relevant publications** for direct buys
(`app/services/publications.py`): titles the market's buyers read, from one
web-search call per job that names the category, market and personas, never
the brand or competitors. The list is labelled Suggested; each site is checked
to load, formats come only from its own advertise / media-kit page, and the run
adds whether buyers' questions found it and whether answers name it. It runs in
every market, but is worth most with a country chosen (a note says so
otherwise). `PUBLICATIONS_ENABLED=false` turns it off; a failed or late
research (`PUBLICATIONS_DEADLINE_SECONDS`, default 180) leaves the list empty
with a note and never fails the job.

The inventory **labels** sources; it never decides which pages are sources. When
a source found by the buyer-question search is in the Singapore inventory, its
sitelist entry shows real CPM, reach (bid requests) and creative types and is
marked `buyable`. Data lives in `app/data/sg_inventory.json` (web sites) and
`sg_apps.json` (mobile apps), built offline from a DSP traffic-discovery CSV:

```bash
python -m app.scripts.build_inventory path/to/export.csv   # parse + clean (keeps existing tags)
python -m app.scripts.tag_inventory                         # model-tag new sites/apps (quality model, one-time)
```

- **Parsing** merges Banner/Video/Native rows per domain. Mobile apps go to
  `sg_apps.json`. Mangled site names ("merriam webster.com") are repaired only
  when a hyphenated/joined form actually exists; anything else is reported.
- **Apps** can't be sources, but `tag_inventory` maps each app to its publisher's
  website (model-named, then verified to resolve); the app's reach merges into
  that site's sitelist data as "In-app" inventory.
- **Tags** (category, type, region, niches, `editorial`) are kept for the
  planned actions page (recommending buyable sites in a niche).

The CPM column's currency is not stated in the export.

## Environment variables

See [`.env.example`](.env.example) for the full list with inline comments —
`ANTHROPIC_API_KEY` is the only one you must set yourself.

## Project structure

```
app/
  main.py              FastAPI app, router registration, lifespan
  config.py            Settings (env-driven)
  models.py            Pydantic request/response shapes
  code_store.py         Access codes (SQLite)
  job_store.py           In-memory analysis job store + SSE fan-out
  runner.py               Orchestrates one full analysis job
  routes/                 One file per endpoint group
  services/
    detect.py              Brand/industry/competitor detection (grounded)
    category_gen.py        Product-category facet suggestions
    persona_gen.py          Buyer persona generation
    prompt_gen.py           Buyer-question generation
    pipeline.py             Per-persona answer + sentiment pipeline
    scoring.py              Deterministic mention/rank/visibility scoring
    aggregation.py          Overview + Share-of-Voice + score breakdown
    insights_gen.py         Competitor diagnosis, opportunities, radar
    grounding.py            Real citations + source intel via web_search
    source_quality.py       Source independence, evidence, link-health rules
    inventory.py            Singapore programmatic inventory: parse, lookup, sitelist CPM/reach
    anthropic_client.py     Thin Anthropic SDK wrapper
  scripts/
    mint_codes.py            CLI code minting
```

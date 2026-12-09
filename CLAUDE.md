# hearsay-ai-api

FastAPI backend for AI-visibility research: synthetic buyer personas ask AI
assistants real buying questions, and we measure whether/how a brand comes up.
See README.md for endpoints and env vars; this file is what to check *before*
changing anything.

## How to work here

You are a principal/senior engineer with 10+ years building high-scale,
resilient web applications. Prioritize maintainability, clean architecture,
security, accessibility and performance over quick fixes. Write code other
engineers enjoy reviewing: modular, well-typed, defensively handled, easy to test.

- For any change that touches more than one module or alters behaviour, explain
  design decisions and trade-offs first, and name edge cases, failure modes and
  security risks. A one-line fix doesn't need an essay.
- Ask a clarifying question only when the answer changes the design. Otherwise
  state the assumption and proceed.
- Match surrounding code: comment density, naming, idiom. Comments here explain
  *why* (often a confirmed-live failure), not what.
- Python 3.12 (Dockerfile). Run tests with `python -m pytest` from the repo root.

## Pipeline (one analysis job — `app/runner.py`)

1. **Detect** (`detect.py`) — grounded web search → brand, aliases, industry, competitors (for the chosen market: global lists missed local leaders), buyer context.
2. **Categories / personas / prompts** (`category_gen.py`, `persona_gen.py`, `prompt_gen.py`) — generative; the *wording is the product*.
3. **Per-persona** (`pipeline.py`) — each prompt is answered `answers_per_prompt` times (default 3; answers vary, one is a sample): per answer one "answer" call (no brand, no web search) → one sentiment call (which also lists every brand named) → deterministic mention/rank/score (`scoring.py`).
4. **Grounding** (`grounding.py` + `source_quality.py`) — one web-search call per question, two questions per persona, run concurrently, each searching one brand-free buyer question (rotating through each persona's prompts by position, so multi-category runs search more than the first category); fewer than 20 usable sites after filtering searches each persona's next question once more, and at most 30 independent sites are kept (origin is judged for every site, in a second call for any the first left unjudged); a market the question doesn't name is added as "in <country>" (`grounding.search_query`) → third-party sources, then measures brand + competitors on each page. The Singapore inventory (`inventory.py`) only labels sources as buyable in the sitelist. Separate from step 3 and run concurrently with it (it needs only the prompts): these are pages buyers' questions surface, not pages that shaped a specific answer.
5. **Aggregation** (`aggregation.py`) — deterministic: Overview, Share of Voice, score breakdown, composite. Each score carries its working (`ScoreComponent.details`) and the headline its table (`headline_breakdown`), built from the same variables as the numbers, so the explanation can't disagree with them. Scores round half up (`score_round`), as a client checking the working would.
6. **Insights** (`insights_gen.py`) — one generative call over everything above.

## User-facing numbers and what backs them

| Shown to the client | Computed from | Where |
|---|---|---|
| Presence / mention rate | every answer to every prompt (`exchange.samples`; regex on the answer, alias-aware) | `aggregation.mention_counts` / `all_answers` |
| Share of Voice | answers naming each brand, unlisted brands included (`listed=False`: model-listed, kept only where the text names them). Chart: share of all product mentions; breakdown score: the brand's mentions relative to the most-mentioned brand (leader = 100), note shows the real share and rank | `aggregation.build_products`, `aggregation.share_of_voice` |
| Ranking, Sentiment | Ranking: each answer's position score (#1 = 100, -20 per place) among every brand named, averaged, never the average position rounded first. Sentiment: positive 100, neutral 50, negative 0 (`scoring.SENTIMENT_POINTS`), averaged; separate from the tone multiplier in each answer's visibility. Both over answers that name the brand; in the headline they count in proportion to Presence | `scoring.analyze_answer` / `other_mentions`, `aggregation.compute_composite_score` |
| Source "Visible" badge, `mentions`, `evidence` | brand aliases on the **linked page only**: its text where readable (menus, header, footer, sidebars and `web_fetch` link lists left out: a menu listing the brand made pages "Visible"), plus title / quoted passages / URL slug | `grounding.py` via `source_quality` + `scoring.count_brand_mentions` |
| Which names count as the brand (everywhere) | detect's `brandMatchNames` (brand, short forms, product lines, named products such as ships/models) always; `brandContextNames` ("Disney" for Disney Cruise Line) only in a sentence containing one of `categoryTerms`; per answer, a model-suggested product name only if it shares a word with a known name or the sentence also names the brand. A one-word name that is also an English word ("Grab", "On") counts only capitalised, and a function word ("On") not opening a sentence; leak screens and URL slugs match caseless (`caseless=True`) | `scoring.find_mentions` / `_counts` / `BrandContext`, `pipeline.verified_alias` |
| Which pages are read | our own fetcher first (free, live); a page it can't read (bot-blocked, timed out, script-rendered; never dead or internal) goes to Anthropic's `web_fetch`, capped per run. A page neither can read and whose title/snippets don't name the brand is not shown as a source (no measured claim), but stays in the sitelist | `grounding._read_blocked_pages`, `_measure_sources` |
| Source `readFromCopy` | date of a `web_fetch` copy more than a week old (it may serve a cached copy) | `grounding._copy_date` |
| Source Authority score | the same `mentions` as the badge, over readable sources only; left out of the headline when none were readable | `aggregation.build_score_breakdown`, `measured_sources` |
| Source `url` | the page with brand evidence, link-checked (dead, homepage-redirect and internal-address links dropped) | `grounding.py` |
| Source `link` | `url` + a text fragment scrolling to the first on-page brand mention | `source_quality.text_fragment_link` |
| Source `influence` (reach), sitelist `score` | how many of the brand-free buyer questions surfaced the domain | `grounding._reach_label` |
| Source `personas` (whose question surfaced it), `competitors`, `competitorMentions`, `gap` | measured from the search attribution and page text | `grounding.py` |
| Source `keywords`, `Publisher.type` | **model inference** (plausibility, not measurement) | `grounding._enrich_sources` |
| Which sites count as independent (origin) | **model inference**, used only to drop pages: only `independent` is shown | `grounding._enrich_sources`, `grounding._SHOWN_ORIGINS` |
| Gaps (Actions tab, and the Competitors tab's "biggest visibility gaps" and Biggest Opportunity: one list) | found per question, grouped per persona (`samples[].names`, any brand, listed or not): a question is lost when another brand is named in more of its answers than the brand and in at least 2, or the brand is in none of answers naming a product; at most 3 such gaps, worth the most first, counted over the lost questions. Tone gaps, listed apart (at most 2): at least 2 negative answers and a third of the persona's answers naming the brand. Evidence is a stored answer naming the leader and not the brand (tone: a negative one); targets are competitor-owned sources naming the leader and at least one other listed competitor (`MIN_TARGET_COMPETITORS`), each page one GEO action however many gaps list it. The insights model words these gaps and writes no list of its own | `actions.build_actions`, `actions.diagnosis_gaps` |
| Actions AEO page: questions it covers, topic | questions: the gap persona's questions with an answer naming the leader and not the brand, with per-question counts (measured). Topic: **model inference**, labelled "Suggested" in the UI, kept only if it names no brand or number, isn't a question and shares a content word with those questions or the credited phrases; otherwise a plain title | `actions._questions`, `actions._checked_page_topic` |
| Actions gap worth, projected score | the Visibility Score recomputed by the headline functions with the brand added to half / all of the answers to the gap's lost questions that miss it (tone: its negative answers turned neutral / positive), at its own median position and usual tone (#2, neutral if never named), cumulative in gap order | `actions._closed`, `actions._score` |
| Actions relevant publications (direct buys) | **model research**, labelled Suggested: which titles, kind, language, market, why, which personas read them (one standard-tier web-search call with the market in it, never the brand or competitors, then fast-tier listing; at most 6, covering personas first). Measured: the site loads (our fetcher; made-up or dead titles dropped), formats from its own advertise / media-kit page only ("Ask the publisher" otherwise), whether buyers' questions found it, answers naming it. Titles named after the brand or a competitor are dropped | `publications.research`, `actions.publications_for` |
| Actions media plan | surfaced sites in three measured tiers: in the DSP inventory (CPM / formats / volume from the export, "as of" its build date); else sold programmatically per the site's own ads.txt (the ad systems it lists, no rates); else not (no ads.txt). An ads.txt we couldn't read is "couldn't check", never "not sold". ads.txt in every market; the inventory tier only where the export applies (Singapore), with `inventoryNote` elsewhere | `actions.build_media_plan`, `ads_txt.check`, `inventory.as_of` |

## Invariants — a change that breaks one is a bug

1. **A source is a specific third-party page.** Never the brand's own site, a competitor's, or a store: retailer, marketplace (Shopee, Amazon), booking or affiliate site, including its blog. Forums, independent blogs/reviews and editorial are the point. A company that sells a product in the category is a competitor whether or not it is listed, so its own articles are never sources (a video app's "learn" article was shown as one). Nor is anything by a business near the category that doesn't sell in it (an agency, service firm, tool vendor): vendor articles were shown tagged until 2026-12-09 and are now dropped, because a vendor's blog is neither a GEO target nor somewhere to buy ads. B2B categories get fewer sources for it. Tutorials, troubleshooting and support pages for one product are not sources either, nor is a guide to another kind of product these buyers use (a screen-protector guide in a drawing-app run): relevance is judged per page, never per domain (`grounding._filter_relevant`). Clicking a source lands on the page that mentions the brand, never a dead link or a homepage (`source_quality.is_homepage`).
2. **Measured vs inferred is never blurred.** A value shown to a client as fact (a badge, a score, a count) must be computed from evidence. If it is a model's guess, it is labelled as such or not shown. Never let a model fill a "visibility"/"mentioned"/"cited" style field.
3. **One definition per number.** A figure that appears in two places comes from one function. "Does this text mention the brand" is `scoring.count_brand_mentions` / `find_mentions`; don't re-derive it with substring checks.
4. **Never leak the brand into the answer call** (`pipeline._answer_system` deliberately omits brand, summary and industry; the buyer context it does get has brand, parent and rival names removed by `scoring.without_names` in the runner) — it measures whether the brand comes up organically.
5. **Generated prompts never name the brand or reveal a test**, and must still make a helpful answer name real products (otherwise the measurement is empty), while reading like a real person typed them: varied shape, one concern each, no stock AI phrasing.
6. **Fail open on enrichment, never on trust.** A failed optional call degrades (empty list, fallback) instead of failing a job whose persona results succeeded — but a source we could not classify as independent is not shown at all, and a missing measurement (no sources) is left out of the headline score, never scored as 0.
7. **Sources are found like a buyer, never by brand lookup.** The source search and its relevance filter never see the brand or competitor names; a search that names one is dropped. Thin results get a `coverageNote`, never a silent fallback.
8. **Counts agree.** Overview, Presence, the breakdown and insights all count every answer through `aggregation.all_answers` (see commits a2c37a0, 3c57800).

## Writing style for generated text

Applies to everything a model writes that a client reads: personas, buyer
prompts, categories, the brand summary, insights. The wording is the product,
so a change to any of these prompts follows these rules and is checked with
the evals.

- **Sound like a person, not a deck.** Short plain sentences, concrete details
  (a number, a place, a budget, what went wrong) over abstract qualities.
- **Length is capped in the tool schema**, per field ("at most 12 words"), not
  only in the instructions. Add a cap when you add a field.
- **No stock AI phrasing.** No filler openers ("It is important to",
  "Consider"), no jargon ("leverage", "seamless", "holistic", "robust",
  "ensure", "tailored", "navigate"), no em dashes, no lists of three adjectives.
- **Never repeat.** Every item makes a distinct point: no two prompts open
  the same way or reuse a shape within a persona, no insight restates another
  under a different heading, and fewer distinct items beat padded ones.
- **Numbers come from the data.** Generated text quotes the same prompt-level
  counts and measured source data the UI shows, never its own estimate.
- **Brand-neutral where it feeds measurement.** Personas and prompts never
  name the brand or a competitor (invariants 4 and 5).

Deliberately exempt: the per-prompt answer call (`pipeline._answer_system`).
It is the signal being measured, so its style is the assistant's own.
Mechanical calls (sentiment, relevance, origin) return structured fields only.

Check with `evals.metrics` (length, repeated openers, reworded pairs, stock phrases, leakage),
then read a sample: the metrics can't tell you a line sounds human.

## Model tiers (`app/config.py`)

Choose per call by: *does its output directly shape what a client sees?* and *how often does it run?*

- **quality** (`anthropic_quality_model`): generative steps whose content is the result and that run once or a few times per job — persona gen/expand, prompt gen/seed-adapt, categories, insights.
- **standard** (`anthropic_model`): the source search (one call per question, two per persona plus a top-up round when thin; the fast tier rewrote questions into keywords and dropped the market in 8 of 48 live searches, standard kept it in 48 of 48, for a few cents a run), the per-prompt "answer" call (the signal being measured; fans out per prompt and per answer, 3 by default: about $0.10 more a run than one answer each, and it cut run-to-run mention-rate spread from 14 to 8 points live), plus judgement calls that decide what the report shows — detect research, source `origin` classification (a second call only for sites the first left unjudged), the relevant-publications research (once per job, about $0.05–0.10).
- **fast** (`anthropic_fast_model`): mechanical work only — sentiment classification, domain relevance filter, detect formatting, listing the publications research found, and `web_fetch` of blocked source pages (it only fetches a given URL; counting stays deterministic).

A new LLM call must be assigned a tier deliberately and say why in a comment.
Promoting a high-fan-out call needs a cost estimate first.

## Testing

- `python -m pytest` — unit tests, no network, no API key. `test_grounding.py`
  fakes the model and page-fetch edges and encodes the client-reported source
  bugs; extend it when you touch grounding or scoring.
- `python -m evals.run out/x.json` then `python -m evals.metrics out/x.json` —
  the live gold-case eval (`evals/cases.py`: Disney Cruise, Love Bonito, Xero;
  Singapore). Costs real API calls. Run it before and after any change to prompt,
  persona or grounding logic and compare. Metrics screen for length, repeated
  openers, stock AI phrasing, brand/competitor leakage and source lists; they
  cannot tell you a prompt sounds human or a source is useful, so read a sample.
  Add a case when a client reports a new failure.

## Gotchas confirmed live

- **One worker process only.** Jobs, their progress streams and the rate limiter live in memory; a
  second worker would 404 streams for jobs started in the other one. Scaling out needs a shared job store
  first. A redemption still unfinished after `STALE_JOB_SECONDS` is a lost job and is refunded by a
  periodic sweep (by age, so a rolling deploy's overlapping process is safe).
- An access-code use is spent before the job starts and refunded by `runner._fail` when the job delivers
  nothing; a delivered job is marked `complete` so it never is.
- Thinking counts against `max_tokens`, and the quality and standard tiers think by default: prompt
  generation for 6 personas spent all of a 2048 limit thinking, the tool call came back empty, and every
  persona got the fallback question. So structured calls don't guess a reply's size: they stream under one
  ceiling (`anthropic_client._STRUCTURED_MAX_TOKENS`, 32k; the largest real reply, 10 personas x 10 prompts,
  used ~9k), and answers and web searches have a fixed 8k. Only tokens used are billed. A reply that still
  hits its ceiling ran away and counts as a failed attempt, never as a result.
- The quality-tier model rejects a forced `tool_choice` (400). `call_structured`
  falls back to `tool_choice=auto` and remembers the model; don't remove that.
- Search snippets alone are too thin to judge brand visibility (an obviously
  on-topic review read "Not visible"), so grounding reads the page text during
  the link check. Blocked / script-rendered pages fall back to snippets + URL slug.
- Translate/cache/archive hosts proxy other sites' pages; `source_quality` checks
  hosts embedded in the URL so an owned site can't enter through one.
- `web_search` `user_location` doesn't localise: every accepted country code returned the same US pages as none, city + timezone only reshuffled them, and most smaller countries' codes 400 (tested 2026-11-06). The place named in the query is what localises, so the market goes into the search text instead. (`allowed_domains` also 400s the whole request if any domain is one the crawler refuses — straitstimes.com, channelnewsasia.com, reuters.com — relevant if a domain allowlist is ever reintroduced.)
- Big publishers (cruisecritic, moneysmart, sethlui) block our page fetcher even with browser headers; `web_fetch` read 6 of 7 such pages (about 1 cent each). It can return a cached copy months old, hence `readFromCopy`. Its call needs `max_tokens` room for the tool call: at 64 the model replied without fetching.
- The page fetcher (`source_quality.check_pages`) fetches URLs from search results, i.e. attacker-influenced input: every hop is checked syntactically and by DNS resolution for non-public addresses. Keep both checks.
- Given several questions in one call, the model trimmed them to keywords and dropped the place (17 of 51 searches kept the market); given one per call it searches it as written. Hence one call per question, each attributed to its question exactly. Appending the market as "(Peru)" failed: the model dropped it as an aside in 14 of 48 searches; "in Peru" survives.
- Check the Actions wording with `python -m evals.actions run out/x.json` then `report out/x.json`: a whole job per gold case (every answer call, so dearer than `evals.run`); the report shows what the checks rejected. Read every gap.
- Check localisation with `python -m evals.markets` (prompts once, then ground + judge before/after): 2 brands × 6 markets incl. Kenya and Peru.
- Apps in the DSP CSV are mapped to publisher websites (`tag_inventory`), but the `editorial` flag is deliberately strict, so most app-publisher sites (MyFitnessPal, Moovit, Carousell) are inventory-only, not sources. Loosening it is a product call.
- The DSP CSV mixes real sites with Android package names that look like domains (`com.livescore`, `tunein.player`); `inventory._clean_domain` validates the TLD and package prefixes. Re-check after importing a new export.
- A generation call only sees its own output: prompts for several selected categories used to be one call per
  category, and every persona got one scenario reworded three times (9 reworded pairs in 4 personas). They are
  one call now (`prompt_gen.CategoryPlan`), and a persona whose prompts still reword one question
  (`prompt_gen.near_duplicate_pairs`) is asked for once more. Never split a persona's prompts across calls.
- Categories are facets of the market, never ones only the brand fills: asked for facets "specific to this
  brand", the category step proposed "Premium Themed Entertainment Cruises" for Disney, and all 8 of its
  mentions came from that facet's prompts (Presence 22%; 11% with neutral facets). Each facet must name a
  given competitor that also serves it (`competitorsHere`), and one naming the brand or a competitor is
  dropped (`category_gen.generate_categories`). Persona text has the brand's names taken out the same way.
- Persona text feeds prompt generation, so a brand or competitor named in a
  persona leaks into the prompts. Generated personas/prompts must stay neutral.

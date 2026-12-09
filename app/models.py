from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints, field_validator


def to_camel(field_name: str) -> str:
    head, *tail = field_name.split("_")
    return head + "".join(word.capitalize() for word in tail)


class CamelModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


# ── Request size limits ──────────────────────────────────────────────
# Every request field below ends up in a billed model call on the server's
# key, so each one is bounded: an unbounded string or list let one request
# send megabytes to the quality model. Generous next to what the UI sends.
NAME_MAX, LINE_MAX, PARAGRAPH_MAX, PROMPT_MAX = 120, 500, 2000, 500
MAX_ALIASES = 25
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=NAME_MAX)]
# One character is allowed: a user may genuinely enter a brand or rival called
# "X". Model-derived aliases are held to 2+ in detect, since a stray 1-letter
# alias ("a") would make every text "mention" the brand.
Alias = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=NAME_MAX)]
Line = Annotated[str, StringConstraints(max_length=LINE_MAX)]
Paragraph = Annotated[str, StringConstraints(max_length=PARAGRAPH_MAX)]
Prompt = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=PROMPT_MAX)]


def _blank_to_none(value: object) -> object:
    return None if isinstance(value, str) and not value.strip() else value


# An optional field left empty arrives as "" from the form; that means "not
# given", never a 422 (confirmed live: an empty Market blocked persona
# generation with "String should have at least 1 character").
OptionalName = Annotated[Name | None, BeforeValidator(_blank_to_none)]
AccessCode = Annotated[str, StringConstraints(strip_whitespace=True, max_length=32)]
def _drop_blanks(value: object) -> object:
    return [v for v in value if not (isinstance(v, str) and not v.strip())] if isinstance(value, list) else value


# Blank entries (an emptied form field) are dropped, not rejected.
Aliases = Annotated[list[Alias], Field(max_length=MAX_ALIASES), BeforeValidator(_drop_blanks)]
# Words that put an ambiguous brand name in context ("cruise", "ship").
CategoryTerms = Annotated[list[Name], Field(max_length=12), BeforeValidator(_drop_blanks)]
MAX_PERSONAS = 10
MAX_PROMPTS_PER_PERSONA = 10
MAX_COMPETITORS = 15


def fit(text: object, limit: int) -> str:
    """Model output trimmed to a request limit, at a word boundary. Every
    model-produced field the frontend sends back goes through this where it is
    produced, or the next request 422s."""
    clean = " ".join(str(text or "").split())
    if len(clean) <= limit:
        return clean
    cut = clean[: limit - 1]
    return (cut.rsplit(" ", 1)[0] if " " in cut else cut).rstrip(" ,;:") + "…"


class Sentiment(str, Enum):
    positive = "Positive"
    neutral = "Neutral"
    negative = "Negative"


# ── Shared input shapes ──────────────────────────────────────────────

class PersonaIn(CamelModel):
    id: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    title: Name
    role: Line
    pains: Line
    criteria: Line
    # Optional so existing callers keep working; when sent, it carries the
    # persona's one-line "what they're trying to decide" framing into prompt
    # generation, which is otherwise only given pains/criteria lists.
    desc: Line = ""


class Competitor(CamelModel):
    name: Name
    # Every real-world variant that should count as a mention of this
    # competitor — the company name itself, common short forms, and any
    # sub-brands. A holding company like "PVH (parent of Tommy Hilfiger and
    # Calvin Klein)" needs both "Tommy Hilfiger" and "Calvin Klein" here,
    # since an AI answer is far more likely to name the sub-brand than the
    # parent company — matching only the literal display name misses almost
    # every real mention (confirmed live: zero matches against an answer
    # that named both sub-brands explicitly).
    match_names: Aliases


# ── /api/access ──────────────────────────────────────────────────────

AccessStatus = Literal["unknown", "revoked", "exhausted", "valid"]


class AccessStatusResponse(CamelModel):
    status: AccessStatus


# ── /api/detect ──────────────────────────────────────────────────────

class DetectRequest(CamelModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    access_code: AccessCode
    # Competitors are the ones buyers in this market choose between: global
    # lists missed the local leaders (wFirma and inFakt in Poland).
    market: OptionalName = None


class DetectResponse(CamelModel):
    brand: str
    # Every real-world name variant that should count as a mention of the
    # brand itself — same rationale as Competitor.match_names above. An AI
    # answer is far more likely to name a specific product line (e.g.
    # "Redmi Note 13") than the parent brand (e.g. "Xiaomi"), or a short
    # form ("Samsung") than a fuller entered name ("Samsung Mobile") —
    # matching only the literal brand string misses those real mentions.
    brand_match_names: list[str]
    # Ambiguous parent/short names ("Disney" for Disney Cruise Line) that count
    # as the brand only in a sentence with one of `category_terms`
    # (scoring.BrandContext). Empty when the brand's names aren't ambiguous.
    brand_context_names: list[str] = Field(default_factory=list)
    category_terms: list[str] = Field(default_factory=list)
    industry: str
    competitors: list[Competitor]
    # Free text, not a fixed enum — describes what kind of real-world choice
    # this actually is (buying software, booking a hotel, choosing a snack
    # brand, hiring an agency...) so persona/prompt generation stop assuming
    # every brand is B2B software being "evaluated" like a vendor.
    buyer_context: str
    # Fuller, user-facing paragraph shown for confirm-or-correct before
    # anything downstream is generated — see the Wizard's "Confirm your
    # brand details" step. Editable; whatever the user submits back flows
    # into persona/prompt generation as brandSummary below.
    brand_summary: str


# ── /api/categories ───────────────────────────────────────────────────

class CategoriesRequest(CamelModel):
    brand: Name
    industry: Line
    competitors: list[Competitor] = Field(default_factory=list, max_length=MAX_COMPETITORS)
    # From detect: categories naming any of these are dropped.
    brand_match_names: Aliases = Field(default_factory=list)
    brand_context_names: Aliases = Field(default_factory=list)
    buyer_context: Paragraph | None = None
    brand_summary: Paragraph | None = None
    access_code: AccessCode


class CategorySuggestion(CamelModel):
    name: Name
    # Scoped to this specific facet, not a copy of the brand's overall
    # buyerContext — a brand can genuinely have multiple distinct buyer
    # types (e.g. Hotel101 sells to both real-estate investors AND
    # short-stay guests), and selecting one facet must narrow to just its
    # relevant buyer type, not leak the other one back in downstream.
    buyer_context: Paragraph


class CategoriesResponse(CamelModel):
    categories: list[CategorySuggestion]


# ── /api/generate-personas ───────────────────────────────────────────

class GeneratePersonasRequest(CamelModel):
    brand: Name
    industry: Line
    competitors: list[Competitor] = Field(default_factory=list, max_length=MAX_COMPETITORS)
    # From detect: taken out of persona text, which feeds prompt generation.
    brand_match_names: Aliases = Field(default_factory=list)
    brand_context_names: Aliases = Field(default_factory=list)
    buyer_context: Paragraph | None = None
    brand_summary: Paragraph | None = None
    market: OptionalName = None
    access_code: AccessCode
    persona_count: int | None = Field(default=None, ge=1, le=MAX_PERSONAS)


class GeneratedPersona(CamelModel):
    id: str
    title: str
    initials: str
    desc: str
    role: str
    pains: str
    criteria: str


class GeneratePersonasResponse(CamelModel):
    personas: list[GeneratedPersona]


# ── /api/personas/expand ─────────────────────────────────────────────

class ExpandPersonaRequest(CamelModel):
    # The one field a user types for a custom persona — everything else
    # below is the same category context /api/generate-personas already
    # takes, used to ground the fill-in fields rather than inventing them
    # from the description alone.
    description: str = Field(min_length=10, max_length=500)
    industry: Line
    competitors: list[Competitor] = Field(default_factory=list, max_length=MAX_COMPETITORS)
    buyer_context: Paragraph | None = None
    brand_summary: Paragraph | None = None
    market: OptionalName = None
    access_code: AccessCode


class ExpandPersonaResponse(CamelModel):
    persona: GeneratedPersona


# ── /api/prompts ─────────────────────────────────────────────────────

class PromptsRequest(CamelModel):
    brand: Name
    industry: Line
    personas: list[PersonaIn] = Field(min_length=1, max_length=MAX_PERSONAS)
    # Optional: when sent, generated prompts that name the brand (any alias) or a
    # competitor are dropped. Without them only the bare brand name is screened.
    competitors: list[Competitor] = Field(default_factory=list, max_length=MAX_COMPETITORS)
    brand_match_names: Aliases = Field(default_factory=list)
    # From detect; see DetectResponse.brand_context_names.
    brand_context_names: Aliases = Field(default_factory=list)
    category_terms: CategoryTerms = Field(default_factory=list)
    buyer_context: Paragraph | None = None
    brand_summary: Paragraph | None = None
    market: OptionalName = None
    access_code: AccessCode
    prompts_per_persona: int | None = Field(default=None, ge=1, le=MAX_PROMPTS_PER_PERSONA)
    # When non-empty, generate prompts_per_persona prompts PER category (each
    # scoped to that category's own name/buyerContext) and concatenate them
    # per persona, instead of one generation pass over the top-level
    # industry/buyerContext — lets a user run personas across every category
    # facet they pick, not just one.
    categories: list[CategorySuggestion] = Field(default_factory=list, max_length=6)


class PromptsResponse(CamelModel):
    prompts: dict[str, list[str]]


class AdaptSeedPromptRequest(CamelModel):
    brand: Name
    industry: Line
    personas: list[PersonaIn] = Field(min_length=1, max_length=MAX_PERSONAS)
    # Optional: when sent, generated prompts that name the brand (any alias) or a
    # competitor are dropped. Without them only the bare brand name is screened.
    competitors: list[Competitor] = Field(default_factory=list, max_length=MAX_COMPETITORS)
    brand_match_names: Aliases = Field(default_factory=list)
    # From detect; see DetectResponse.brand_context_names.
    brand_context_names: Aliases = Field(default_factory=list)
    category_terms: CategoryTerms = Field(default_factory=list)
    seed_prompt: Prompt
    buyer_context: Paragraph | None = None
    brand_summary: Paragraph | None = None
    market: OptionalName = None
    access_code: AccessCode


class AdaptSeedPromptResponse(CamelModel):
    # One adapted prompt per persona — a single seed question in, one
    # persona-voiced variant out, not a list like PromptsResponse.
    prompts: dict[str, str]


# ── /api/analysis ────────────────────────────────────────────────────

class AnalysisRequest(CamelModel):
    brand: Name
    # Optional/defaults empty for callers that don't send it yet — falls
    # back to matching on the bare brand string, today's behavior.
    brand_match_names: Aliases = Field(default_factory=list)
    # From detect; see DetectResponse.brand_context_names.
    brand_context_names: Aliases = Field(default_factory=list)
    category_terms: CategoryTerms = Field(default_factory=list)
    industry: Line
    competitors: list[Competitor] = Field(default_factory=list, max_length=MAX_COMPETITORS)
    buyer_context: Paragraph | None = None
    brand_summary: Paragraph | None = None
    market: OptionalName = None
    # Bounded: every persona and prompt is a billed call (and a search), and one
    # access-code use pays for the whole job. Generous next to the UI's 4 x 3.
    personas: list[PersonaIn] = Field(min_length=1, max_length=MAX_PERSONAS)
    prompts: Annotated[dict[str, list[Prompt]], Field(max_length=MAX_PERSONAS)]
    access_code: AccessCode

    @field_validator("prompts", mode="before")
    @classmethod
    def _drop_blank_prompts(cls, value: object) -> object:
        # A prompt the user cleared in the editor arrives as ""; it was never
        # a question, so it's dropped rather than failing the whole run.
        if isinstance(value, dict):
            return {k: _drop_blanks(v) for k, v in value.items()}
        return value

    @field_validator("prompts")
    @classmethod
    def _cap_prompts(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        if any(len(p) > MAX_PROMPTS_PER_PERSONA for p in value.values()):
            raise ValueError(f"at most {MAX_PROMPTS_PER_PERSONA} prompts per persona")
        return value


class AnalysisStartResponse(CamelModel):
    job_id: str


# ── Per-persona pipeline result ──────────────────────────────────────

class ResponsePart(CamelModel):
    text: str
    kind: Literal["brand", "competitor", "normal"]
    # Canonical entity name for brand/competitor parts (e.g. "Xiaomi" even
    # when text is "Redmi Note 13") — lets downstream aggregation attribute
    # a mention to the right entity directly, instead of re-matching text
    # against an alias list that can go stale the moment mention detection
    # picks up an alias (LLM-recognized sub-brand, etc.) the aggregation
    # layer doesn't independently know about. None for kind="normal".
    name: str | None = None


class AnswerSample(CamelModel):
    """One answer to a prompt. Answers to the same prompt vary (confirmed
    live: re-asked 5 times, whether Nike came up changed in 5 of 6 prompts),
    so each prompt is asked several times and every count uses all of them."""

    mentioned: bool
    sentiment: Sentiment
    rank: int | None
    vis: int
    # Canonical names of every brand the answer names, in order: the brand,
    # listed competitors, and unlisted brands found in the text itself.
    names: list[str] = Field(default_factory=list)
    # The answer itself, kept server-side and never serialised: the result and
    # the progress stream carry only the shown answer per prompt, so their size
    # stays flat as answers per prompt (and later, assistants) grow. Actions
    # quotes from it; GET /api/analysis/{id}/answers serves it on request.
    parts: list[ResponsePart] = Field(default_factory=list, exclude=True)


class PersonaExchange(CamelModel):
    """One prompt. The top-level fields and `parts` are the answer shown;
    `samples` are every answer to it (the shown one first), which is what the
    counts use."""

    prompt: str
    mentioned: bool
    sentiment: Sentiment
    rank: int | None
    vis: int
    quote: str
    parts: list[ResponsePart]
    samples: list[AnswerSample] = Field(default_factory=list)


PersonaOpportunity = Literal["Defend", "Grow", "High", "Critical Gap"]


class PersonaResult(CamelModel):
    prompt: str
    mentioned: bool
    sentiment: Sentiment
    vis: int
    rank: int | None
    quote: str
    parts: list[ResponsePart]
    exchanges: list[PersonaExchange]  # one entry per prompt asked, in the order they were sent
    # Deterministic read on this persona's competitive position, from vis/mentioned
    # alone (see pipeline._classify_opportunity) — not mentioned at all is always a
    # "Critical Gap" regardless of how the other personas are doing.
    opportunity: PersonaOpportunity
    # Prompts whose calls failed after retries; they're left out of every count
    # above rather than failing the persona.
    failed_prompts: int = 0


PersonaStatus = Literal["waiting", "running", "done", "error"]


class PersonaEvent(CamelModel):
    persona_id: str
    status: PersonaStatus
    result: PersonaResult | None = None
    error: str | None = None


# ── Aggregation / sources / sitelist ─────────────────────────────────

class Overview(CamelModel):
    visibility_score: int
    mentioned: int
    total: int
    mention_rate: float
    avg_sentiment: Sentiment
    # Answers naming the brand, by tone: the counts behind avg_sentiment and
    # the breakdown's Sentiment (the card counted personas until 2026-12-09).
    positive: int = 0
    neutral: int = 0
    negative: int = 0
    top_competitor: str | None
    failed_count: int = 0  # personas whose pipeline errored out entirely, excluded from the stats above
    # Prompts that couldn't be answered (inside personas that otherwise
    # succeeded), also excluded from `total`; see the Presence note.
    failed_prompts: int = 0


class Product(CamelModel):
    name: str
    count: int
    share: float
    is_brand: bool = False
    # False for a brand the answers named that isn't the brand or a listed
    # competitor (found in the answer text, not guessed).
    listed: bool = True


class DetailRow(CamelModel):
    label: str
    value: str


class ReceiptLine(CamelModel):
    label: str
    count: int
    points: int  # worth of one counted item
    subtotal: int  # count x points


class Receipt(CamelModel):
    """A weighted average as a receipt: sum(count x points) / divisor = result.
    Built from the same numbers as the score (aggregation.build_score_breakdown),
    so the client renders it without parsing the text working. `unit` is the
    singular noun for what is counted ("answer")."""

    unit: str
    lines: list[ReceiptLine]
    total: int
    divisor: int
    result: int


class ScoreDetail(CamelModel):
    """How one score was worked out, from the same numbers that produced it
    (aggregation.build_score_breakdown), so the explanation can't drift from
    the score. Shown to clients when they expand a score."""

    measures: str
    calculation: list[str] = Field(default_factory=list)
    rows_title: str = ""
    rows: list[DetailRow] = Field(default_factory=list)
    # Only for scores that are a weighted average of counts; clients fall back
    # to calculation/rows without it.
    receipt: Receipt | None = None


class ScoreComponent(CamelModel):
    name: str
    score: int
    note: str
    details: ScoreDetail | None = None


class HeadlineRow(CamelModel):
    name: str
    score: int
    weight: float
    # 1.0, or Presence / 100 for the scores that count at Presence's strength.
    factor: float
    points: float


class HeadlineBreakdown(CamelModel):
    """The Visibility Score as the sum of its parts (aggregation.headline_breakdown,
    the one definition the score itself comes from)."""

    score: int
    rows: list[HeadlineRow]
    notes: list[str] = Field(default_factory=list)


class CompetitorDiagnosis(CamelModel):
    rival_wins: list[str]
    brand_wins: list[str]
    gaps: list[str]


class RadarCategory(CamelModel):
    name: str
    score: int


# In Citation.count, Publisher.mentions, Community.mentions and SourceIntel.cited
# the number is distinct pages found on that domain by the buyer-question
# search — not brand mentions. Brand evidence is SourceIntel.mentions.
class Citation(CamelModel):
    domain: str
    title: str
    count: int


class Publisher(CamelModel):
    name: str
    type: str
    mentions: int


class Community(CamelModel):
    name: str
    platform: str
    mentions: int


class SourceIntel(CamelModel):
    domain: str
    url: str
    # The linked page's title.
    title: str = ""
    category: str
    # Reach label, e.g. "High reach · 3 of 4 buyer questions": how many of the
    # brand-free buyer questions surfaced this domain.
    influence: str
    cited: int
    # `keywords` is a best-effort model inference from the domain's title.
    # `personas` (whose buyer question surfaced this source) and `competitors`
    # (named on its pages, most first) are measured — see grounding.py.
    keywords: list[str]
    personas: list[str]
    # The same personas by id: titles are for display and can repeat.
    persona_ids: list[str] = Field(default_factory=list)
    competitors: list[str]
    # `visibility` is NOT inferred: it's derived from `mentions`, the brand's
    # evidence on this domain's pages (page text, title, quoted passages, URL
    # slug) — see source_quality.py. "Not visible" means no evidence in what we
    # could read, not proof of absence.
    # "Couldn't verify": the page couldn't be read (it blocks automated checks)
    # and its title/snippet don't name the brand, so presence is unknown.
    visibility: Literal["Visible", "Weak visibility", "Not visible", "Couldn't verify"]
    mentions: int = 0
    # The title/passage backing `visibility` (empty when mentions == 0). `url`
    # above is the specific page this evidence came from, link-checked.
    evidence: str = ""
    # `url` plus a text fragment that scrolls the browser to the first brand
    # mention; equal to `url` when there is no on-page mention to point at.
    link: str = ""
    # ISO date of the copy this page was measured on, when it was read through
    # web_fetch from a copy more than a week old (it blocks our own fetcher);
    # None for a live read.
    read_from_copy: str | None = None
    # Same measure as `mentions`, per competitor named on these pages.
    competitor_mentions: dict[str, int] = Field(default_factory=dict)
    # Per competitor named on the page, the passage naming them (found like
    # `evidence`): what Actions quotes for an outreach target.
    competitor_evidence: dict[str, str] = Field(default_factory=dict)
    # Only when not visible: "competitor-owned" (rivals named here) or "open".
    gap: Literal["competitor-owned", "open"] | None = None
    # Model inference, labelled as such in the UI: "vendor" = written by a
    # business in or near the category (its lists may favour itself), not the
    # brand or a listed competitor; stores are never sources at all.
    origin: Literal["independent", "vendor"] = "independent"


class SourceQuery(CamelModel):
    """One search the source step actually ran, for transparency."""

    persona: str | None
    question: str | None
    query: str
    # True when the model put a brand/competitor name in the query anyway;
    # its results were discarded.
    dropped: bool = False
    # True when the search returned an error instead of results.
    failed: bool = False


class Sources(CamelModel):
    citations: list[Citation]
    publishers: list[Publisher]
    communities: list[Community]
    source_intel: list[SourceIntel] = Field(default_factory=list)
    queries: list[SourceQuery] = Field(default_factory=list)
    # Set when a persona's question went unsearched or few sources came back,
    # so a short list reads as thin coverage rather than "nobody discusses this".
    coverage_note: str | None = None


class SitelistEntry(CamelModel):
    name: str
    category: str
    # Reach, 0-100 (grounding.reach_share). None when fewer than two buyer
    # questions were searched, where it can't rank anything.
    score: int | None
    inventory: list[str]
    availability: str
    cpm: str
    buyable: bool
    # Measured from the search: how many buyer questions surfaced the site, and
    # whose (persona ids).
    questions: int = 0
    persona_ids: list[str] = Field(default_factory=list)
    # From the DSP inventory, when the site is in it (else empty / None): the
    # same figures as `inventory` / `cpm` / `availability`, as numbers.
    formats: list[str] = Field(default_factory=list)
    cpm_min: float | None = None
    cpm_max: float | None = None
    bid_requests: int | None = None
    # Measured from the site's ads.txt (ads_txt.py): "sells" lists ad systems
    # authorised to sell it, "none" has no file, "unknown" couldn't be read.
    ads_txt: Literal["sells", "none", "unknown"] | None = None
    sellers: list[str] = Field(default_factory=list)


# ── Actions (app.services.actions) ───────────────────────────────────
# Every number here is measured or computed; generated text is the gap
# `statement` / `label` and only when `generated` says so.

class NamedCount(CamelModel):
    name: str
    answers: int


class GapEvidence(CamelModel):
    """A stored answer naming the leader and not the brand, quoted whole."""

    prompt: str
    parts: list[ResponsePart]


class GapQuestion(CamelModel):
    """One of the questions behind a gap (actions._lost_question for a
    "named_instead" gap; one with a negative answer for a "tone" gap).
    Counts over its answers."""

    prompt: str
    answers: int
    leader_answers: int
    brand_answers: int
    negative_answers: int = 0


class GapTarget(CamelModel):
    """A source page naming the gap's leader and not the brand."""

    domain: str
    url: str
    link: str
    title: str
    # The page's passage naming the leader; empty when only its slug did.
    passage: str
    # Buyer questions that found the page.
    reach: int
    # Found by this persona's own question, not another's.
    surfaced_by_persona: bool
    origin: Literal["independent", "vendor"] = "independent"


class Gap(CamelModel):
    """One persona's gap, the only definition of one: both the Actions tab and
    the Competitors tab's "biggest visibility gaps" show these.

    "named_instead": the persona's questions where another brand (listed or
    not) beats the brand, or the brand is in none of the answers; the counts
    below are over those questions. "tone": answers naming the brand are
    negative often enough to be a pattern (actions.TONE_MIN_NEGATIVE); the
    counts are over the persona's answers that name it."""

    id: str
    kind: Literal["named_instead", "tone"] = "named_instead"
    persona_id: str
    persona: str
    # Short name for the chart and plan; the persona title unless generated.
    label: str
    statement: str
    # True when `statement` / `label` were written by the model and passed the
    # checks in insights_gen; False for the plain fallback.
    generated: bool = False
    # Phrases the leader is credited with, each found word for word in an
    # answer that names it (insights_gen); empty until then.
    credited: list[str] = Field(default_factory=list)
    answers: int
    brand_answers: int
    # The brand named most in the gap's questions; "" for a tone gap.
    leader: str
    leader_answers: int
    # Tone gaps: answers naming the brand that are negative.
    negative_answers: int = 0
    # The leader and the next brand, by answers naming them in the gap's questions.
    competitors: list[NamedCount]
    evidence: GapEvidence | None
    # The questions the AEO page should cover, in prompt order.
    questions: list[GapQuestion] = Field(default_factory=list)
    # The subject of that page, written by the model (insights_gen) and kept
    # only if it passes actions._checked_page_topic; None means the plain title.
    page_topic: str | None = None
    targets: list[GapTarget]
    # Visibility points this gap adds, closed in half / all of the answers that
    # miss the brand, taken in gap order so they add up to the projection.
    worth_low: int
    worth_high: int


class ActionItem(CamelModel):
    id: str
    channel: Literal["AEO", "GEO", "Programmatic"]
    title: str
    gap_id: str | None = None
    # Every gap the action closes, in gap order (gap_id is the first). A GEO
    # page that names the leader of several gaps is one action, not one each.
    gap_ids: list[str] = Field(default_factory=list)
    url: str | None = None


class MediaSite(CamelModel):
    domain: str
    questions: int
    persona_ids: list[str]
    formats: list[str]
    cpm_min: float
    cpm_max: float
    bid_requests: int


class ProgrammaticSite(CamelModel):
    """A surfaced site outside the DSP inventory whose ads.txt lists sellers:
    buyable through those exchanges, rates unknown."""

    domain: str
    questions: int
    persona_ids: list[str]
    sellers: list[str]


class Publication(CamelModel):
    """A title the market's buyers read, for direct buys (app.services.publications).
    Which titles, kind, language, market, why and persona_ids are a model's
    research, labelled Suggested; the rest is measured."""

    name: str
    domain: str
    kind: str
    language: str
    market: str
    why: str
    # Suggested: the personas the research says read it.
    persona_ids: list[str]
    # Measured: personas whose own buyer questions found the site this run.
    found_by_persona_ids: list[str] = Field(default_factory=list)
    # Measured: buyer questions that found it, and answers naming it.
    questions: int = 0
    named_in_answers: int = 0
    # Measured: formats its own advertise page names, and that page.
    formats: list[str] = Field(default_factory=list)
    advertise_url: str | None = None


class MediaPlan(CamelModel):
    # Always true since ads.txt works in every market; kept so a client can
    # tell a plan from an older report's absent one.
    available: bool
    # In the DSP inventory: rates, formats and volume from the export.
    sites: list[MediaSite] = Field(default_factory=list)
    # Not in it, but its ads.txt lists sellers.
    programmatic: list[ProgrammaticSite] = Field(default_factory=list)
    # No ads.txt: bought direct, or reached by outreach.
    not_programmatic: list[str] = Field(default_factory=list)
    # ads.txt couldn't be read (blocked, timed out): not counted as either.
    unchecked: list[str] = Field(default_factory=list)
    inventory_as_of: str | None = None
    # Set outside the markets the DSP inventory covers (Singapore today).
    inventory_note: str | None = None
    note: str | None = None
    # Direct buys, researched for the market (empty, with a note, on failure).
    publications: list[Publication] = Field(default_factory=list)
    publications_note: str | None = None


class PersonaTopics(CamelModel):
    """Contextual targeting topics for one persona: model-suggested, labelled
    as such, screened for brand and competitor names."""

    persona_id: str
    topics: list[str]


class ActionsBrief(CamelModel):
    score: int
    # The Visibility Score with every gap closed in half / all of its answers.
    projected_low: int
    projected_high: int
    # The position and tone the brand is assumed to get where it is added:
    # its own median where it is named (or #2, neutral if it never is).
    assumed_rank: int
    assumed_sentiment: Sentiment
    gaps: list[Gap]
    # Personas where the brand is named and loses none of the questions.
    strongest: list[str]
    actions: list[ActionItem]
    media: MediaPlan
    # One-line summary; generated (and checked) when `verdict_generated`.
    verdict: str = ""
    verdict_generated: bool = False
    # Only when the media plan is available: they're for contextual buys.
    topics: list[PersonaTopics] = Field(default_factory=list)


class AnalysisComplete(CamelModel):
    overview: Overview
    products: list[Product]
    sources: Sources
    sitelist: list[SitelistEntry]
    score_breakdown: list[ScoreComponent]
    competitor_diagnosis: CompetitorDiagnosis
    radar: list[RadarCategory]
    headline: HeadlineBreakdown | None = None
    actions: ActionsBrief | None = None
    # Set when the diagnosis, radar and Actions wording are missing because the insights step
    # failed or ran out of time, so the client can say so instead of showing
    # empty tabs.
    insights_note: str | None = None


class JobStatus(str, Enum):
    running = "running"
    complete = "complete"
    error = "error"


class AnswerOut(CamelModel):
    """One stored answer, served on request (AnswerSample.parts is never in the result)."""

    mentioned: bool
    sentiment: Sentiment
    rank: int | None
    names: list[str]
    parts: list[ResponsePart]


class PromptAnswers(CamelModel):
    prompt: str
    answers: list[AnswerOut]


class PersonaAnswers(CamelModel):
    persona_id: str
    prompts: list[PromptAnswers]


# ── Saved reports (app.reports, CodeStore.save_report) ───────────────
# A finished job is saved under the access code that paid for it, so a code
# with no runs left can still open its past reports. Kept REPORT_TTL_DAYS.

class ReportSummary(CamelModel):
    job_id: str
    created_at: str
    brand: str
    industry: str
    market: str | None = None
    personas: int
    visibility_score: int


class StoredReport(CamelModel):
    job_id: str
    created_at: str
    brand: str
    industry: str
    market: str | None = None
    competitors: list[Competitor]
    personas: list[PersonaIn]
    persona_results: dict[str, PersonaResult]
    result: AnalysisComplete
    # Every answer's text, which the result leaves out (AnswerSample.parts).
    answers: dict[str, PersonaAnswers]


class ReportsRequest(CamelModel):
    access_code: AccessCode


class OpenReportRequest(CamelModel):
    access_code: AccessCode
    job_id: Annotated[str, StringConstraints(min_length=1, max_length=64)]


class JobSnapshot(CamelModel):
    job_id: str
    status: JobStatus
    personas: dict[str, PersonaEvent]
    result: AnalysisComplete | None = None
    error: str | None = None

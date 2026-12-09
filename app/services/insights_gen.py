"""§07 Competitive insights — one AI reasoning pass over a completed analysis.

Competitor diagnosis (why rivals win / where the brand wins / gaps), the
wording of the Actions brief, and the brand-strength radar all need judgment over the
whole run (every persona's mentions/sentiment/rank, share of voice, cited
sources) — not something deterministic math (app.services.aggregation) or
search grounding alone produces. Bundled into one structured call rather than
three since they all reason over identical evidence — same principle as
category_gen.py's one call covering several facets.

This is synthesis over already-collected data, not the organic-mention
signal being measured (that's pipeline.py's job). It runs once per job on the
quality model (its text is what a client reads), is fed the same prompt-level
counts and measured source data the UI shows so its claims can't contradict
them, and fails open (empty results) rather than sinking the job.

Actions are chosen and counted by app.services.actions before this call; it
only words them (a statement and label per gap, the phrases the leader is
credited with, the topic of a page covering the questions it wins, a verdict,
contextual topics), and actions.apply_generated
keeps each piece only if it passes its checks.
"""
from __future__ import annotations

import json
import logging

from app.config import get_settings
from app.models import (
    Competitor,
    CompetitorDiagnosis,
    PersonaIn,
    PersonaResult,
    Product,
    RadarCategory,
    Sources,
)
from app.services import aggregation
from app.services.anthropic_client import call_structured
from app.services.common import clean_str_list

logger = logging.getLogger("hearsay.insights")

_TOOL_NAME = "generate_competitive_insights"
_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "rivalWins": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Themes where competitors consistently beat the brand across the persona results. Each at most 12 words.",
        },
        "brandWins": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Themes where the brand itself comes out ahead. Each at most 12 words.",
        },
        "gaps": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Buyer scenarios/query types the brand is essentially invisible in. Each at most 12 words.",
        },
        "radarCategories": {
            "type": "array",
            "minItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "score": {"type": "integer"},
                },
                "required": ["name", "score"],
            },
            "description": (
                "ALWAYS return at least 3-6 dimensions, even for a brand with thin or zero organic mentions — "
                "never an empty array. Pick dimensions that genuinely matter to how buyers in THIS category "
                "judge their choice (e.g. 'Ingredient Transparency' for a skincare brand, 'Room Comfort' for a "
                "hotel) — never default to generic software axes like 'Technical' or 'Enterprise' unless the "
                "brand actually is enterprise software. Score each 0-100 for how strongly this brand comes "
                "across on that dimension. When the persona evidence is rich, ground scores in it directly; "
                "when it's thin (few or no mentions), still choose sensible dimensions from the brand/industry "
                "context and score them conservatively low rather than omitting the dimension — a brand's "
                "near-invisibility is itself a real (low) score on every dimension, not a reason to skip radar."
            ),
        },
    },
    "required": ["rivalWins", "brandWins", "gaps", "radarCategories"],
}

# Added to the schema only when there is an Actions brief to word. Caps match
# actions.*_MAX_WORDS, which reject anything longer.
_ACTIONS_PROPERTY = {
    "type": "object",
    "properties": {
        "gaps": {
            "type": "array",
            "description": "One entry per gap given under Actions, by its id.",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "label": {"type": "string", "description": (
                        "At most 3 words. For kind named_instead, what this buyer is after, e.g. 'Couples' "
                        "evenings'; for kind tone, what the answers hold against the brand, e.g. 'Student "
                        "pricing'. No brand names.")},
                    "statement": {"type": "string", "description": (
                        "At most 30 words. For kind named_instead: who this buyer is sent to on these questions "
                        "and what those answers reward. For kind tone: what the negative answers say about the "
                        "brand, e.g. 'AI calls you overpriced for students'. From the answers given, only numbers "
                        "given for this gap. No advice.")},
                    "credited": {"type": "array", "items": {"type": "string"}, "description": (
                        "Up to 3 phrases, at most 6 words each, copied exactly from the answers given. For kind "
                        "named_instead, what the leader is praised for in the same sentence; for kind tone, what "
                        "the brand is criticised for in a sentence naming it. No brand names in the phrase.")},
                    "pageTopic": {"type": "string", "description": (
                        "At most 10 words. The subject of one page on the brand's own site that would answer "
                        "every question in questionsLeaderWins (for kind tone, the criticism in negativeAnswers), "
                        "e.g. 'Running payroll for a first "
                        "hire'. A subject in the buyers' own terms, not a question, headline or promise. "
                        "No brand names, no numbers.")},
                },
                "required": ["id", "label", "statement", "credited", "pageTopic"],
            },
        },
        "verdict": {"type": "string", "description": (
            "At most 30 words: where the brand leads, where it loses, and what closing the gaps is worth, using "
            "only the numbers given.")},
        "topics": {
            "type": "array",
            "description": "Only when topicPersonas is given: contextual ad-targeting topics per persona.",
            "items": {
                "type": "object",
                "properties": {
                    "personaId": {"type": "string"},
                    "topics": {"type": "array", "items": {"type": "string"},
                               "description": "Up to 4 topics, at most 4 words each, that this buyer reads about. No brand names."},
                },
                "required": ["personaId", "topics"],
            },
        },
    },
    "required": ["gaps", "verdict"],
}


def _schema(with_actions: bool) -> dict:
    """With an Actions brief, its gaps are the only gaps (actions.Gap): the
    model words them and writes no list of its own, which disagreed with them
    (it listed question-level losses Actions summed away)."""
    if not with_actions:
        return _INPUT_SCHEMA
    properties = {k: v for k, v in _INPUT_SCHEMA["properties"].items() if k != "gaps"}
    return {**_INPUT_SCHEMA, "properties": {**properties, "actions": _ACTIONS_PROPERTY},
            "required": [*(r for r in _INPUT_SCHEMA["required"] if r != "gaps"), "actions"]}

_SYSTEM = (
    "You are a competitive-intelligence analyst reviewing the completed results of an AI-visibility study: "
    "real AI-generated answers to realistic buyer questions, scored for whether/how/where a brand got "
    "mentioned versus its named competitors. For rivalWins/brandWins/gaps/actions, reason only from the "
    "evidence given — every claim should trace back to a specific persona result, product share, or cited "
    "source in the data, not generic industry knowledge. Be concrete and specific, never generic filler "
    "advice. The one exception is the radar: even when a brand has thin or zero organic mentions to reason "
    "from directly, still choose dimensions from the brand/industry/buyer context and score them (low, if "
    "that's what the near-invisibility warrants) — never leave radar empty just because the rest of the "
    "evidence is thin. Radar dimensions must be chosen to fit this specific brand's actual category and buyer "
    "context, not assumed to be software-buyer axes. Actions are already chosen and counted: word only the "
    "gaps given, by id, from the answers and numbers given for each, and never add a gap, a number or a fix. "
    "Write like a sharp colleague, not a consultant "
    "deck: short, plain sentences with the specific number or example up front. No filler openers "
    "('It is important to', 'Consider'), no jargon ('leverage', 'ensure', 'robust', 'holistic', "
    "'synergy'), no em dashes. Every item must make a distinct point. A gap must not restate a rivalWin, and "
    "no two gap statements may open the same way. If the data only supports a few distinct points, return "
    "fewer items rather than padding."
)


def _user_prompt(
    *,
    brand: str,
    industry: str,
    buyer_context: str | None,
    brand_summary: str | None,
    market: str | None,
    competitors: list[Competitor],
    personas: list[PersonaIn],
    results: dict[str, PersonaResult],
    products: list[Product],
    sources: Sources,
    actions: dict | None = None,
) -> str:
    # Answer-level, from the same function as every number the UI shows
    # ("mentioned in 14 of 36 answers") — a persona-level boolean let the text
    # say "2 of 4 personas".
    persona_summaries = []
    for persona in personas:
        result = results.get(persona.id)
        if result is None:
            continue
        exchanges = result.exchanges or []
        mentioned, total = aggregation.mention_counts({persona.id: result})
        persona_summaries.append({
            "title": persona.title,
            "answersMentioningBrand": f"{mentioned} of {total}",
            "exchanges": [
                {"prompt": ex.prompt,
                 "answersMentioningBrand": f"{sum(1 for a in ex.samples if a.mentioned)} of {len(ex.samples)}"
                 if ex.samples else ("1 of 1" if ex.mentioned else "0 of 1"),
                 "shownAnswer": {"sentiment": ex.sentiment.value, "rank": ex.rank, "quote": ex.quote}}
                for ex in exchanges
            ],
        })
    mentioned_all, total_all = aggregation.mention_counts(results)

    lines = [
        f"Brand: {brand}",
        f"Industry: {industry}",
        f"Competitors: {', '.join(c.name for c in competitors) if competitors else 'none specified'}",
    ]
    if buyer_context:
        lines.append(f"Buyer context: {buyer_context}")
    if brand_summary:
        lines.append(f"Brand summary: {brand_summary}")
    if market:
        lines.append(f"Market: {market}")
    lines.append(
        f"\nThe brand was mentioned in {mentioned_all} of {total_all} answers (each buyer query was asked "
        f"{aggregation.answers_per_prompt(results)} times). Use answer counts like this, never persona counts."
    )
    lines.append(f"\nPersona results:\n{json.dumps(persona_summaries, indent=2)}")
    lines.append(
        f"\nShare of voice (answers naming each brand; listed=false means not one of the given competitors):\n"
        f"{json.dumps([p.model_dump(by_alias=True) for p in products], indent=2)}"
    )
    # Measured per source: who surfaced it, whether the brand and each rival
    # are named on it, and the gap.
    source_rows = [
        {"domain": i.domain, "type": i.category, "reach": i.influence, "surfacedBy": i.personas,
         "brandVisibility": i.visibility, "brandMentions": i.mentions,
         "competitorMentions": i.competitor_mentions, "gap": i.gap, "origin": i.origin}
        for i in sources.source_intel[:12]
    ]
    lines.append(
        "\nThird-party sources that buyers' own questions surfaced (searched without the brand; brand and "
        "competitor mentions measured on each page; origin \"vendor\" means another business in the category "
        "wrote it, so call it a vendor's article, never independent opinion; \"Couldn't verify\" means the page couldn't be read, so "
        f"brand presence there is unknown, not absent):\n{json.dumps(source_rows, indent=2) if source_rows else 'none found'}"
    )
    if actions is not None:
        lines.append(
            "\nActions (chosen and counted already; word each gap by id, quote phrases only from its answers):\n"
            f"{json.dumps(actions, indent=2)}"
        )
    lines.append(
        "\nProduce the competitor diagnosis, the brand-strength radar"
        + (", and the wording for the Actions." if actions is not None else ".")
    )
    return "\n".join(lines)


def _parse_each(raw: object, model: type) -> list:
    out = []
    for entry in raw if isinstance(raw, list) else []:
        if not isinstance(entry, dict):
            continue
        try:
            out.append(model(**entry))
        except Exception:  # noqa: BLE001 - skip one bad entry, keep the rest
            logger.warning("skipping malformed %s entry: %r", model.__name__, entry)
    return out


async def generate_insights(
    *,
    api_key: str,
    brand: str,
    industry: str,
    buyer_context: str | None,
    brand_summary: str | None,
    market: str | None,
    competitors: list[Competitor],
    personas: list[PersonaIn],
    results: dict[str, PersonaResult],
    products: list[Product],
    sources: Sources,
    actions: dict | None = None,
) -> tuple[CompetitorDiagnosis, list[RadarCategory], dict | None]:
    """(diagnosis, radar, raw Actions wording). The wording is unchecked: pass
    it to actions.apply_generated."""
    settings = get_settings()
    empty = (CompetitorDiagnosis(rival_wins=[], brand_wins=[], gaps=[]), [], None)

    if not results:
        return empty

    try:
        result = await call_structured(
            api_key=api_key,
            model=settings.anthropic_quality_model,
            system=_SYSTEM,
            user=_user_prompt(
                brand=brand,
                industry=industry,
                buyer_context=buyer_context,
                brand_summary=brand_summary,
                market=market,
                competitors=competitors,
                personas=personas,
                results=results,
                products=products,
                sources=sources,
                actions=actions,
            ),
            tool_name=_TOOL_NAME,
            tool_description="Return the competitor diagnosis, radar categories and the Actions wording.",
            input_schema=_schema(actions is not None),
            # Same failure mode confirmed live in grounding.py's source
            # enrichment call: rivalWins/brandWins/gaps/actions/
            # radarCategories in one JSON tool call can legitimately exceed
            # 2048 tokens for a verbose run, and the last field in the
            # schema is exactly what gets cut when that happens.
        )
        # Tool output isn't a hard type guarantee; anything unparseable falls
        # through to the same fail-open empty result as a call failure.
        diagnosis = CompetitorDiagnosis(
            rival_wins=clean_str_list(result.get("rivalWins")),
            brand_wins=clean_str_list(result.get("brandWins")),
            gaps=clean_str_list(result.get("gaps")),
        )
        # Validated entry by entry: one malformed entry used to raise and
        # empty the whole diagnosis/radar with it.
        radar = _parse_each(result.get("radarCategories"), RadarCategory)
        for r in radar:
            r.score = max(0, min(100, r.score))
        wording = result.get("actions") if isinstance(result.get("actions"), dict) else None
        return diagnosis, radar, wording
    except Exception:
        logger.exception("insights generation failed, returning empty insights")
        return empty

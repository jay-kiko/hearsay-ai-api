"""Actions: where the brand is losing, what closing it is worth, and what to do.

Deterministic, over data the run already measured: no model call here. Which
personas are gaps, who leads them, the answer quoted as evidence, the pages to
target and the sites to buy are all counted, and what a gap is worth is the
Visibility Score recomputed with the same functions as the headline
(aggregation.build_score_breakdown -> headline_breakdown), so the projection
can't disagree with the score it starts from. The only words written here are
plain fallbacks; insights_gen may replace a gap's statement and label with
checked, generated ones.
"""
from __future__ import annotations

import math
from collections import Counter
from statistics import median

from app.models import (
    ActionItem,
    ActionsBrief,
    AnswerSample,
    Competitor,
    Gap,
    GapEvidence,
    GapTarget,
    MediaPlan,
    MediaSite,
    NamedCount,
    PersonaIn,
    PersonaResult,
    Sentiment,
    SitelistEntry,
    Sources,
)
from app.services import aggregation, inventory
from app.services.scoring import compute_visibility_score

MAX_GAPS = 3
MAX_TARGETS_PER_GAP = 3
# Bars beside the brand's own: the leader and the next competitor.
_BAR_COMPETITORS = 2
# Where the brand is assumed to land in an answer it is added to, when it was
# never named anywhere in the run and so has no position or tone of its own.
DEFAULT_RANK = 2
DEFAULT_SENTIMENT = Sentiment.neutral


def _answers(result: PersonaResult) -> list[tuple[str, AnswerSample]]:
    """(prompt, answer) for every answer to the persona: the same answers
    aggregation.all_answers counts, so every count here agrees with Presence."""
    return [(ex.prompt, a) for ex in result.exchanges for a in aggregation.exchange_answers(ex)]


# ── Gap selection ────────────────────────────────────────────────────

def _persona_counts(result: PersonaResult, brand: str, competitors: list[Competitor]) -> tuple[int, int, list[NamedCount]]:
    """(answers naming the brand, answers, listed competitors by answers naming them, most first)."""
    answers = [a for _, a in _answers(result)]
    brand_n = sum(1 for a in answers if a.mentioned)
    order = {c.name: i for i, c in enumerate(competitors)}
    named = Counter(n for a in answers for n in set(a.names) if n in order)
    ranked = sorted((NamedCount(name=c.name, answers=named[c.name]) for c in competitors),
                    key=lambda x: (-x.answers, order[x.name]))
    return brand_n, len(answers), ranked


def _evidence(result: PersonaResult, leader: str) -> GapEvidence | None:
    """The first answer, in prompt order, that names the leader and not the
    brand. A real stored answer, quoted whole with its names marked."""
    for prompt, answer in _answers(result):
        if not answer.mentioned and leader in answer.names:
            if answer.parts:
                return GapEvidence(prompt=prompt, parts=answer.parts)
    return None


def _targets(sources: Sources, persona_id: str, leader: str) -> list[GapTarget]:
    """Pages that name the leader and not the brand: the persona's own search
    first, then any other buyer question's, each by how many questions found it."""
    pages = [s for s in sources.source_intel if s.gap == "competitor-owned" and leader in s.competitor_mentions]
    pages.sort(key=lambda s: (persona_id not in s.persona_ids, -_reach(s), s.domain))
    return [
        GapTarget(domain=s.domain, url=s.url, link=s.link or s.url, title=s.title,
                  passage=s.competitor_evidence.get(leader, ""), reach=_reach(s),
                  surfaced_by_persona=persona_id in s.persona_ids, origin=s.origin)
        for s in pages[:MAX_TARGETS_PER_GAP]
    ]


def _reach(source) -> int:
    # How many buyer questions found the page: one question is searched per
    # persona (grounding._questions_to_search), so it is the personas it was
    # attributed to, the count behind its "3 of 4 buyer questions" label.
    return len(source.persona_ids)


def fallback_statement(persona: str, leader: str, leader_n: int, brand_n: int, total: int) -> str:
    return f"Buyers like {persona} hear {leader} in {leader_n} of {total} answers, and you in {brand_n}."


# ── Projected score ──────────────────────────────────────────────────

def _assumed_placement(results: dict[str, PersonaResult]) -> tuple[int, Sentiment]:
    """How the brand does where it is already named: its median position and
    most common tone. Defaults when it was never named."""
    named = [a for a in aggregation.all_answers(results) if a.mentioned]
    ranks = [a.rank for a in named if a.rank is not None]
    rank = math.floor(median(ranks) + 0.5) if ranks else DEFAULT_RANK
    tones = Counter(a.sentiment for a in named)
    return rank, (tones.most_common(1)[0][0] if tones else DEFAULT_SENTIMENT)


def _with_brand(answer: AnswerSample, brand: str, rank: int, sentiment: Sentiment) -> AnswerSample:
    position = min(rank, len(answer.names) + 1)
    names = [n for n in answer.names if n != brand]
    names.insert(position - 1, brand)
    return answer.model_copy(update={
        "mentioned": True, "rank": position, "sentiment": sentiment, "names": names,
        "vis": compute_visibility_score(True, position, sentiment),
    })


def _closed(results: dict[str, PersonaResult], persona_id: str, leader: str, share: float, *,
            brand: str, rank: int, sentiment: Sentiment) -> dict[str, PersonaResult]:
    """`results` with the brand named in `share` of the persona's answers that
    miss it: the ones naming the leader first, in prompt order."""
    result = results[persona_id]
    exchanges = [ex.model_copy(update={"samples": list(aggregation.exchange_answers(ex))})
                 for ex in result.exchanges]
    missing = [(i, j) for i, ex in enumerate(exchanges) for j, a in enumerate(ex.samples) if not a.mentioned]
    missing.sort(key=lambda ij: leader not in exchanges[ij[0]].samples[ij[1]].names)
    for i, j in missing[:math.ceil(len(missing) * share)]:
        exchanges[i].samples[j] = _with_brand(exchanges[i].samples[j], brand, rank, sentiment)
    return {**results, persona_id: result.model_copy(update={"exchanges": exchanges})}


def _score(results: dict[str, PersonaResult], brand: str, competitors: list[Competitor], sources: Sources) -> int:
    """The Visibility Score exactly as the runner computes it."""
    products = aggregation.build_products(results, brand, competitors)
    breakdown = aggregation.build_score_breakdown(results, products, brand, sources)
    return aggregation.headline_breakdown(
        breakdown, has_sources=bool(aggregation.measured_sources(sources))).score


# ── Media plan ───────────────────────────────────────────────────────

def build_media_plan(sitelist: list[SitelistEntry], market: str | None) -> MediaPlan:
    """Sites buyers' questions surfaced that are in the DSP inventory, read
    from the inventory directly so it doesn't depend on the sitelist overlay."""
    if not (inventory.applies_to(market) and inventory.load_sites()):
        return MediaPlan(available=False, note="Ad inventory isn't available for this market yet.")
    sites, elsewhere = [], []
    for entry in sitelist:
        fields = inventory.sitelist_fields(entry.name)
        if fields is None:
            elsewhere.append(entry.name)
            continue
        sites.append(MediaSite(domain=entry.name, questions=entry.questions, persona_ids=entry.persona_ids,
                               formats=fields["formats"], cpm_min=fields["cpmMin"], cpm_max=fields["cpmMax"],
                               bid_requests=fields["bidRequests"]))
    sites.sort(key=lambda s: (-s.questions, -s.bid_requests, s.domain))
    return MediaPlan(available=True, sites=sites, not_in_inventory=elsewhere,
                     inventory_as_of=inventory.as_of(),
                     note=None if sites else "None of the sites buyers' questions found are in the ad inventory.")


# ── Plan ─────────────────────────────────────────────────────────────

def _plan(gaps: list[Gap], media: MediaPlan) -> list[ActionItem]:
    """Fixed wording, one kind of action per discipline, in gap order. A page
    answering the question (AEO), getting named where rivals are (GEO), and
    buying the sites (programmatic: reach only, no projected points)."""
    actions: list[ActionItem] = []
    for gap in gaps:
        if gap.evidence:
            actions.append(ActionItem(id=f"{gap.id}-aeo", channel="AEO", gap_id=gap.id,
                                      title=f"Publish a page that answers: “{gap.evidence.prompt}”"))
        for n, target in enumerate(gap.targets, 1):
            actions.append(ActionItem(id=f"{gap.id}-geo{n}", channel="GEO", gap_id=gap.id, url=target.link,
                                      title=f"Get named on {target.domain}" + (f": {target.title}" if target.title else "")))
    if media.sites:
        n = len(media.sites)
        actions.append(ActionItem(id="media", channel="Programmatic",
                                  title=f"Buy placements on the {n} site{'s' if n != 1 else ''} buyers' questions found"))
    return actions


# ── Brief ────────────────────────────────────────────────────────────

def build_actions(
    *,
    results: dict[str, PersonaResult],
    personas: list[PersonaIn],
    brand: str,
    competitors: list[Competitor],
    sources: Sources,
    sitelist: list[SitelistEntry],
    market: str | None,
) -> ActionsBrief:
    titles = {p.id: p.title for p in personas}
    today = _score(results, brand, competitors, sources)

    candidates = []
    strongest = []
    for pid, result in results.items():
        brand_n, total, ranked = _persona_counts(result, brand, competitors)
        if not total:
            continue
        lead = ranked[0] if ranked else None
        if lead and lead.answers > brand_n:
            candidates.append((lead.answers - brand_n, -brand_n, pid, brand_n, total, ranked))
        elif brand_n:
            strongest.append(pid)
    # Biggest lead over the brand first; on a tie, where the brand is named least.
    candidates.sort(key=lambda c: (-c[0], c[1], list(results).index(c[2])))

    rank, sentiment = _assumed_placement(results)
    gaps: list[Gap] = []
    low_results, high_results = results, results
    low_prev = high_prev = today
    for n, (_, _, pid, brand_n, total, ranked) in enumerate(candidates[:MAX_GAPS], 1):
        leader = ranked[0]
        # Cumulative in gap order, so each gap's worth is its step on the way
        # to the projected range and the steps add up to it exactly.
        low_results = _closed(low_results, pid, leader.name, 0.5, brand=brand, rank=rank, sentiment=sentiment)
        high_results = _closed(high_results, pid, leader.name, 1.0, brand=brand, rank=rank, sentiment=sentiment)
        low, high = _score(low_results, brand, competitors, sources), _score(high_results, brand, competitors, sources)
        title = titles.get(pid, pid)
        gaps.append(Gap(
            id=f"g{n}", persona_id=pid, persona=title, label=title,
            statement=fallback_statement(title, leader.name, leader.answers, brand_n, total),
            answers=total, brand_answers=brand_n, leader=leader.name, leader_answers=leader.answers,
            competitors=ranked[:_BAR_COMPETITORS],
            evidence=_evidence(results[pid], leader.name),
            targets=_targets(sources, pid, leader.name),
            worth_low=low - low_prev, worth_high=high - high_prev,
        ))
        low_prev, high_prev = low, high

    media = build_media_plan(sitelist, market)
    return ActionsBrief(
        score=today, projected_low=low_prev, projected_high=high_prev,
        assumed_rank=rank, assumed_sentiment=sentiment,
        gaps=gaps, strongest=strongest, actions=_plan(gaps, media), media=media,
    )

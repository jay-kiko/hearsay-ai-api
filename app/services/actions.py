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
import re
from collections import Counter
from statistics import median

from app.models import (
    ActionItem,
    ActionsBrief,
    AnswerSample,
    Competitor,
    Gap,
    GapEvidence,
    GapQuestion,
    GapTarget,
    MediaPlan,
    MediaSite,
    NamedCount,
    PersonaIn,
    PersonaResult,
    PersonaTopics,
    ProgrammaticSite,
    Publication,
    Sentiment,
    SitelistEntry,
    Sources,
)
from app.services import aggregation, inventory
from app.services.scoring import (
    BrandContext,
    compute_visibility_score,
    count_brand_mentions,
    find_mentions,
    sentence_around,
)

MAX_GAPS = 3
MAX_TARGETS_PER_GAP = 3
# Listed competitors a GEO target must name, the leader included (_targets).
MIN_TARGET_COMPETITORS = 2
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
# Found per question, grouped per persona. Summed per persona, a brand that
# leads a persona overall hid the questions it loses outright (Acrobat led
# every persona but was in 0 of 6 answers on one-time editors under $50), and
# only listed competitors could lead, so a brand losing to brands detect never
# listed got no gap at all.

# A question's leader must be named in at least this many of its answers (3
# by default), so one odd answer can't make a gap.
MIN_LEAD_ANSWERS = 2
MAX_TONE_GAPS = 2
# A tone gap: at least this many negative answers, and at least this share of
# the persona's answers that name the brand. One unlucky answer never is.
TONE_MIN_NEGATIVE = 2
TONE_MIN_SHARE = 1 / 3


def _named_counts(answers: list[AnswerSample], brand: str) -> Counter:
    """Answers naming each brand other than ours, listed or not (names holds
    every brand an answer named, verified against its text)."""
    return Counter(n for a in answers for n in set(a.names) if n != brand)


def _top(counts: Counter, order: dict[str, int]) -> list[NamedCount]:
    """Most-named first; on a tie, listed competitors in their order, then by name."""
    return [NamedCount(name=n, answers=c) for n, c in
            sorted(counts.items(), key=lambda kv: (-kv[1], order.get(kv[0], len(order)), kv[0]))]


def _lost_question(answers: list[AnswerSample], brand: str, order: dict[str, int]) -> bool:
    """Another brand is named in more of the question's answers than ours (in
    at least MIN_LEAD_ANSWERS of them), or ours is in none of answers that
    name some product. A question no answer names a product in measures nothing."""
    ranked = _top(_named_counts(answers, brand), order)
    if not ranked:
        return False
    brand_n = sum(1 for a in answers if a.mentioned)
    lead = ranked[0].answers
    return brand_n == 0 or (lead >= min(MIN_LEAD_ANSWERS, len(answers)) and lead > brand_n)


def _lost_questions(result: PersonaResult, brand: str, order: dict[str, int]) -> list[int]:
    return [i for i, ex in enumerate(result.exchanges)
            if _lost_question(aggregation.exchange_answers(ex), brand, order)]


def _in(result: PersonaResult, indices: list[int]) -> list[tuple[str, AnswerSample]]:
    return [(result.exchanges[i].prompt, a) for i in indices for a in aggregation.exchange_answers(result.exchanges[i])]


def _evidence(answers: list[tuple[str, AnswerSample]], leader: str | None) -> GapEvidence | None:
    """The first answer, in prompt order, that names the leader and not the
    brand (for a tone gap, leader=None: the first negative one). A real stored
    answer, quoted whole with its names marked."""
    for prompt, answer in answers:
        hit = (not answer.mentioned and leader in answer.names) if leader else \
            (answer.mentioned and answer.sentiment == Sentiment.negative)
        if hit and answer.parts:
            return GapEvidence(prompt=prompt, parts=answer.parts)
    return None


def _question_counts(result: PersonaResult, indices: list[int], leader: str) -> list[GapQuestion]:
    out = []
    for i in indices:
        ex = result.exchanges[i]
        answers = aggregation.exchange_answers(ex)
        out.append(GapQuestion(
            prompt=ex.prompt, answers=len(answers),
            leader_answers=sum(1 for a in answers if leader and leader in a.names),
            brand_answers=sum(1 for a in answers if a.mentioned),
            negative_answers=sum(1 for a in answers if a.mentioned and a.sentiment == Sentiment.negative),
        ))
    return out


def _negative_questions(result: PersonaResult) -> list[int]:
    return [i for i, ex in enumerate(result.exchanges)
            if any(a.mentioned and a.sentiment == Sentiment.negative for a in aggregation.exchange_answers(ex))]


def _tone_counts(result: PersonaResult) -> tuple[int, int]:
    """(answers naming the brand, the negative ones)."""
    named = [a for _, a in _answers(result) if a.mentioned]
    return len(named), sum(1 for a in named if a.sentiment == Sentiment.negative)


def _is_tone_gap(named: int, negative: int) -> bool:
    return negative >= TONE_MIN_NEGATIVE and negative >= named * TONE_MIN_SHARE


def _targets(sources: Sources, persona_id: str, leader: str) -> list[GapTarget]:
    """Pages that name the leader and not the brand, and at least one other
    listed competitor: the persona's own search first, then any other buyer
    question's, each by how many questions found it.

    A page naming only the leader is about it, or mentions it in passing (a
    screen-protector guide "for drawing on <app>" was a target live); one
    comparing several is where the brand could be added. It stays a source."""
    pages = [s for s in sources.source_intel if s.gap == "competitor-owned" and s.competitor_mentions.get(leader)
             and sum(1 for n in s.competitor_mentions.values() if n) >= MIN_TARGET_COMPETITORS]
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


def fallback_statement(persona: str, leader: str, leader_n: int, brand_n: int, total: int, questions: int = 0) -> str:
    where = f"on {questions} of their questions" if questions else ""
    return f"Buyers like {persona} hear {leader} in {leader_n} of {total} answers {where}, and you in {brand_n}.".replace("  ", " ").replace(" ,", ",")


def fallback_tone_statement(persona: str, negative: int, named: int) -> str:
    return f"{negative} of the {named} answers to {persona} that name you describe you negatively."


def fallback_verdict(gaps: list[Gap], strongest: list[str], titles: dict[str, str], score: int,
                     projected_low: int, projected_high: int) -> str:
    lead = f"You lead with {_and([titles.get(p, p) for p in strongest])}. " if strongest else ""
    if not gaps:
        return lead + "No brand beats you on any question, and no persona hears you described negatively."
    lost = [g.persona for g in gaps if g.kind == "named_instead"]
    tone = [g.persona for g in gaps if g.kind == "tone"]
    parts = []
    if lost:
        parts.append(f"Another brand is named instead of you on some of {_and(lost)}'s questions.")
    if tone:
        parts.append(f"Answers to {_and(tone)} often describe you negatively.")
    closing = "this gap" if len(gaps) == 1 else f"these {len(gaps)} gaps"
    return (lead + " ".join(parts) +
            f" Closing {closing} is worth {projected_low - score} to {projected_high - score} points of Visibility.")


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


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


def _copied(result: PersonaResult):
    return [ex.model_copy(update={"samples": list(aggregation.exchange_answers(ex))}) for ex in result.exchanges]


def _closed(results: dict[str, PersonaResult], persona_id: str, leader: str, share: float, *,
            brand: str, rank: int, sentiment: Sentiment, questions: list[int] | None = None) -> dict[str, PersonaResult]:
    """`results` with the brand named in `share` of the answers that miss it,
    in the given questions of the persona (all of them by default): the ones
    naming the leader first, in prompt order."""
    result = results[persona_id]
    exchanges = _copied(result)
    wanted = set(range(len(exchanges)) if questions is None else questions)
    missing = [(i, j) for i, ex in enumerate(exchanges) if i in wanted
               for j, a in enumerate(ex.samples) if not a.mentioned]
    missing.sort(key=lambda ij: leader not in exchanges[ij[0]].samples[ij[1]].names)
    for i, j in missing[:math.ceil(len(missing) * share)]:
        exchanges[i].samples[j] = _with_brand(exchanges[i].samples[j], brand, rank, sentiment)
    return {**results, persona_id: result.model_copy(update={"exchanges": exchanges})}


def _gap_leader(result: PersonaResult, indices: list[int], brand: str, order: dict[str, int]) -> NamedCount:
    """The brand named in the most answers across the persona's lost questions."""
    return _top(_named_counts([a for _, a in _in(result, indices)], brand), order)[0]


def _toned(results: dict[str, PersonaResult], persona_id: str, sentiment: Sentiment) -> dict[str, PersonaResult]:
    """`results` with the persona's negative answers about the brand given
    `sentiment` instead, at the same position."""
    result = results[persona_id]
    exchanges = _copied(result)
    for ex in exchanges:
        for j, a in enumerate(ex.samples):
            if a.mentioned and a.sentiment == Sentiment.negative:
                ex.samples[j] = a.model_copy(update={
                    "sentiment": sentiment, "vis": compute_visibility_score(True, a.rank, sentiment)})
    return {**results, persona_id: result.model_copy(update={"exchanges": exchanges})}


def _score(results: dict[str, PersonaResult], brand: str, competitors: list[Competitor], sources: Sources) -> int:
    """The Visibility Score exactly as the runner computes it."""
    products = aggregation.build_products(results, brand, competitors)
    breakdown = aggregation.build_score_breakdown(results, products, brand, sources)
    return aggregation.headline_breakdown(
        breakdown, has_sources=bool(aggregation.measured_sources(sources))).score


# ── Media plan ───────────────────────────────────────────────────────

# The DSP export covers Singapore only (inventory.applies_to).
INVENTORY_NOTE = ("Formats, rates and volume come from our ad inventory, which covers Singapore only for now. "
                  "Here, sites are listed by the ad exchanges their ads.txt names.")

def build_media_plan(sitelist: list[SitelistEntry], market: str | None) -> MediaPlan:
    """Sites buyers' questions surfaced, in three measured tiers: in the DSP
    inventory (rates from the export, read directly so it doesn't depend on
    the sitelist overlay), sold programmatically per the site's ads.txt (no
    rates), and not sold that way. A site whose ads.txt couldn't be read is
    listed apart, never counted as not selling. ads.txt applies in every
    market; the inventory tier only where the export does (Singapore)."""
    use_inventory = inventory.applies_to(market) and bool(inventory.load_sites())
    sites: list[MediaSite] = []
    programmatic: list[ProgrammaticSite] = []
    direct: list[str] = []
    unchecked: list[str] = []
    for entry in sitelist:
        fields = inventory.sitelist_fields(entry.name) if use_inventory else None
        if fields is not None:
            sites.append(MediaSite(domain=entry.name, questions=entry.questions, persona_ids=entry.persona_ids,
                                   formats=fields["formats"], cpm_min=fields["cpmMin"], cpm_max=fields["cpmMax"],
                                   bid_requests=fields["bidRequests"]))
        elif entry.ads_txt == "sells":
            programmatic.append(ProgrammaticSite(domain=entry.name, questions=entry.questions,
                                                 persona_ids=entry.persona_ids, sellers=entry.sellers))
        elif entry.ads_txt == "none":
            direct.append(entry.name)
        else:
            unchecked.append(entry.name)
    sites.sort(key=lambda s: (-s.questions, -s.bid_requests, s.domain))
    programmatic.sort(key=lambda s: (-s.questions, s.domain))
    return MediaPlan(
        available=True, sites=sites, programmatic=programmatic, not_programmatic=direct, unchecked=unchecked,
        inventory_as_of=inventory.as_of() if use_inventory else None,
        inventory_note=None if use_inventory else INVENTORY_NOTE,
        note=None if sites or programmatic else "None of the sites buyers' questions found sell ads programmatically.",
    )


PUBLICATIONS_NO_MARKET = ("No market was chosen, so these are titles read internationally. Choose a country to "
                          "get the titles buyers there read, in their languages.")
PUBLICATIONS_FAILED = "Publications couldn't be researched this run."


def publications_for(candidates: list | None, *, sitelist: list[SitelistEntry],
                     results: dict[str, PersonaResult], market: str | None) -> tuple[list[Publication], str | None]:
    """The researched titles with what this run measured about each: which
    personas' own questions found the site, and how many answers name it
    (the brand matcher, so one definition of "names"). None means the
    research failed: no list, and a note saying so."""
    if candidates is None:
        return [], PUBLICATIONS_FAILED
    found = {e.name: e for e in sitelist}
    texts = [t for a in aggregation.all_answers(results) if (t := _text(a))]
    out = []
    for c in candidates:
        entry = found.get(c.domain)
        out.append(Publication(
            name=c.name, domain=c.domain, kind=c.kind, language=c.language, market=c.market, why=c.why,
            persona_ids=c.persona_ids, found_by_persona_ids=list(entry.persona_ids) if entry else [],
            questions=entry.questions if entry else 0,
            named_in_answers=sum(1 for t in texts if count_brand_mentions(t, c.name, [c.name])),
            formats=c.formats, advertise_url=c.advertise_url,
        ))
    return out, None if market else PUBLICATIONS_NO_MARKET


# ── Plan ─────────────────────────────────────────────────────────────

def _plan(gaps: list[Gap], media: MediaPlan) -> list[ActionItem]:
    """One kind of action per discipline, in gap order. A page on the topic of
    the questions the leader wins (AEO), getting named where rivals are (GEO),
    and buying the sites (programmatic: reach only, no projected points).

    The AEO page is a topic, never one buyer's question copied: the gap spans
    several questions, and answers draw on pages that cover a subject. The
    topic is the model's checked wording; without one, a plain title."""
    actions: list[ActionItem] = []
    # Gaps that share a leader draw on the same few pages naming it (3 gaps x
    # 3 targets listed 4 pages 9 times live), so one action per page, listed
    # under the first gap that targets it and closing every gap that does.
    pages: dict[str, ActionItem] = {}
    for gap in gaps:
        if n := len(gap.questions):
            if gap.page_topic:
                title = f"Publish a page on: {gap.page_topic}"
            elif gap.kind == "tone":
                title = (f"Publish a page answering what {gap.negative_answers} negative "
                         f"answer{'s' if gap.negative_answers != 1 else ''} say about you")
            else:
                title = f"Publish a page covering the {n} question{'s' if n != 1 else ''} {gap.leader} wins"
            actions.append(ActionItem(id=f"{gap.id}-aeo", channel="AEO", gap_id=gap.id, gap_ids=[gap.id], title=title))
        for target in gap.targets:
            if item := pages.get(target.url):
                item.gap_ids.append(gap.id)
                continue
            pages[target.url] = item = ActionItem(
                id=f"{gap.id}-geo{len(pages) + 1}", channel="GEO", gap_id=gap.id, gap_ids=[gap.id], url=target.link,
                title=f"Get named on {target.domain}" + (f": {target.title}" if target.title else ""))
            actions.append(item)
    if n := len(media.sites) + len(media.programmatic):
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
    publications: list | None = (),
) -> ActionsBrief:
    titles = {p.id: p.title for p in personas}
    today = _score(results, brand, competitors, sources)

    order = {c.name: i for i, c in enumerate(competitors)}
    rank, sentiment = _assumed_placement(results)

    lost: list[tuple[str, list[int]]] = []
    tone: list[tuple[int, int, str]] = []
    strongest = []
    for pid, result in results.items():
        if not _answers(result):
            continue
        if indices := _lost_questions(result, brand, order):
            lost.append((pid, indices))
        elif any(a.mentioned for _, a in _answers(result)):
            strongest.append(pid)
        named, negative = _tone_counts(result)
        if _is_tone_gap(named, negative):
            tone.append((negative, named, pid))

    # Worth the most first, each on its own (no other gap closed); on a tie,
    # the persona with more questions lost. Then cumulative, in that order.
    def alone(pid: str, indices: list[int]) -> int:
        leader = _gap_leader(results[pid], indices, brand, order).name
        closed = _closed(results, pid, leader, 1.0, brand=brand, rank=rank, sentiment=sentiment, questions=indices)
        return _score(closed, brand, competitors, sources)
    position = {pid: i for i, pid in enumerate(results)}
    lost.sort(key=lambda c: (-alone(*c), -len(c[1]), position[c[0]]))
    tone.sort(key=lambda c: (-c[0], -c[0] / c[1], position[c[2]]))

    gaps: list[Gap] = []
    low_results, high_results = results, results
    low_prev = high_prev = today

    def step() -> tuple[int, int]:
        return _score(low_results, brand, competitors, sources), _score(high_results, brand, competitors, sources)

    for pid, indices in lost[:MAX_GAPS]:
        result, title = results[pid], titles.get(pid, pid)
        answers = _in(result, indices)
        leader = _gap_leader(result, indices, brand, order)
        brand_n = sum(1 for _, a in answers if a.mentioned)
        # Cumulative in gap order, so each gap's worth is its step on the way
        # to the projected range and the steps add up to it exactly.
        low_results = _closed(low_results, pid, leader.name, 0.5, brand=brand, rank=rank, sentiment=sentiment,
                              questions=indices)
        high_results = _closed(high_results, pid, leader.name, 1.0, brand=brand, rank=rank, sentiment=sentiment,
                               questions=indices)
        low, high = step()
        gaps.append(Gap(
            id=f"g{len(gaps) + 1}", kind="named_instead", persona_id=pid, persona=title, label=title,
            statement=fallback_statement(title, leader.name, leader.answers, brand_n, len(answers), len(indices)),
            answers=len(answers), brand_answers=brand_n, leader=leader.name, leader_answers=leader.answers,
            competitors=_top(_named_counts([a for _, a in answers], brand), order)[:_BAR_COMPETITORS],
            evidence=_evidence(answers, leader.name),
            questions=_question_counts(result, indices, leader.name),
            targets=_targets(sources, pid, leader.name),
            worth_low=low - low_prev, worth_high=high - high_prev,
        ))
        low_prev, high_prev = low, high

    # Tone gaps are listed on their own: Sentiment is 10% of the score (at
    # Presence's strength), so ranked by points they'd never make the top
    # three, yet answers running a brand down are what a client must hear.
    for negative, named, pid in tone[:MAX_TONE_GAPS]:
        result, title = results[pid], titles.get(pid, pid)
        low_results = _toned(low_results, pid, Sentiment.neutral)
        high_results = _toned(high_results, pid, Sentiment.positive)
        low, high = step()
        gaps.append(Gap(
            id=f"g{len(gaps) + 1}", kind="tone", persona_id=pid, persona=title, label=title,
            statement=fallback_tone_statement(title, negative, named),
            answers=named, brand_answers=named, leader="", leader_answers=0, negative_answers=negative,
            competitors=[], evidence=_evidence(_answers(result), None),
            questions=_question_counts(result, _negative_questions(result), ""),
            targets=[], worth_low=low - low_prev, worth_high=high - high_prev,
        ))
        low_prev, high_prev = low, high

    media = build_media_plan(sitelist, market)
    pubs, pubs_note = publications_for(publications, sitelist=sitelist, results=results, market=market)
    media = media.model_copy(update={"publications": pubs, "publications_note": pubs_note})
    return ActionsBrief(
        score=today, projected_low=low_prev, projected_high=high_prev,
        assumed_rank=rank, assumed_sentiment=sentiment,
        gaps=gaps, strongest=strongest, actions=_plan(gaps, media), media=media,
        verdict=fallback_verdict(gaps, strongest, titles, today, low_prev, high_prev),
    )


# ── Generated wording (insights_gen writes it, these check it) ───────
# The model only words what the numbers above already say. Each piece is kept
# only if it passes every check; otherwise the plain fallback stays, so a bad
# reply can never put a wrong number or name in front of a client.

STATEMENT_MAX_WORDS = 30
LABEL_MAX_WORDS = 3
PHRASE_MAX_WORDS = 6
VERDICT_MAX_WORDS = 30
TOPIC_MAX_WORDS = 4
PAGE_TOPIC_MAX_WORDS = 10
MAX_PHRASES = 3
MAX_TOPICS = 4
# Shared with evals.metrics' screen; the writing rules in CLAUDE.md.
STOCK_WORDS = ("seamless", "leverage", "holistic", "robust", "ensure", "tailored", "navigate", "it is important to")
_EVIDENCE_ANSWERS = 3


def _text(answer: AnswerSample) -> str:
    return "".join(p.text for p in answer.parts)


def _gap_answers(result: PersonaResult, gap: Gap) -> list[AnswerSample]:
    """The answers to the gap's questions."""
    prompts = {q.prompt for q in gap.questions}
    return [a for prompt, a in _answers(result) if prompt in prompts]


def _quoted_answers(result: PersonaResult, gap: Gap) -> list[str]:
    """Texts the gap's wording may quote: answers to its questions naming the
    leader and not the brand, or for a tone gap, the negative ones."""
    if gap.kind == "tone":
        hits = [a for a in _gap_answers(result, gap) if a.mentioned and a.sentiment == Sentiment.negative]
    else:
        hits = [a for a in _gap_answers(result, gap) if not a.mentioned and gap.leader in a.names]
    return [t for a in hits if (t := _text(a))]


def _gap_input(g: Gap, result: PersonaResult) -> dict:
    quoted = _quoted_answers(result, g)[:_EVIDENCE_ANSWERS]
    if g.kind == "tone":
        return {"id": g.id, "kind": "tone", "persona": g.persona,
                "negativeAnswersAboutYou": f"{g.negative_answers} of {g.answers} answers naming you",
                "worthIfFixed": f"{g.worth_low} to {g.worth_high} points",
                "questionsWithNegativeAnswers": [q.prompt for q in g.questions],
                "negativeAnswers": quoted}
    return {"id": g.id, "kind": "named_instead", "persona": g.persona, "leader": g.leader,
            "questionsLost": len(g.questions),
            "answersNamingLeader": f"{g.leader_answers} of {g.answers}",
            "answersNamingYou": f"{g.brand_answers} of {g.answers}",
            "worthIfClosed": f"{g.worth_low} to {g.worth_high} points",
            "questionsLeaderWins": [q.prompt for q in g.questions],
            "answersNamingLeaderNotYou": quoted}


def generation_input(brief: ActionsBrief, results: dict[str, PersonaResult], personas: list[PersonaIn]) -> dict:
    """What the insights call is given to word Actions: the computed numbers and
    real answers only, so its words can be checked against them."""
    titles = {p.id: p.title for p in personas}
    out = {
        "visibilityToday": brief.score,
        "projectedIfGapsClose": f"{brief.projected_low} to {brief.projected_high}",
        "personasYouLead": [titles.get(p, p) for p in brief.strongest],
        "gaps": [_gap_input(g, results[g.persona_id]) for g in brief.gaps],
    }
    if brief.media.available:
        out["topicPersonas"] = [{"id": p.id, "persona": p.title} for p in personas if p.id in results]
    return out


def diagnosis_gaps(brief: ActionsBrief) -> list[str]:
    """The Competitors tab's "biggest visibility gaps": the Actions gaps, one
    line each, so both tabs show one list with the same counts."""
    lines = []
    for g in brief.gaps:
        if g.kind == "tone":
            lines.append(f"{g.label}: {g.negative_answers} of {g.answers} answers naming you are negative")
        else:
            lines.append(f"{g.label}: {g.leader} in {g.leader_answers} of {g.answers} answers, you in {g.brand_answers}")
    return lines


def _words(text: str) -> int:
    return len(text.split())


def _numbers(text: str) -> set[int]:
    return {int(n) for n in re.findall(r"\d+", text)}


def _plain(text: object, max_words: int) -> str | None:
    """Stripped text within its cap and free of stock phrasing, else None."""
    if not isinstance(text, str) or not (text := " ".join(text.split())):
        return None
    lowered = text.lower()
    if _words(text) > max_words or "\u2014" in text or any(w in lowered for w in STOCK_WORDS):
        return None
    return text


class _Names:
    """Brand and competitor matching for the checks: the same matcher as every
    count (invariant 3), caseless as leak screens are, with context names
    ("Disney") counting anywhere."""

    def __init__(self, brand: str, competitors: list[Competitor], brand_match_names: list[str],
                 context: BrandContext | None):
        self.brand, self.competitors = brand, competitors
        self.brand_names = [*brand_match_names, *(context.names if context else ())]

    def mentions(self, text: str):
        return find_mentions(text, self.brand, self.competitors, self.brand_names, caseless=True)

    def names_any(self, text: str) -> bool:
        return bool(self.mentions(text))


def _checked_statement(text: object, gap: Gap, allowed_names: set[str], names: _Names) -> str | None:
    text = _plain(text, STATEMENT_MAX_WORDS)
    if text is None:
        return None
    allowed_numbers = {gap.answers, gap.brand_answers, gap.leader_answers, gap.negative_answers, len(gap.questions),
                       *(c.answers for c in gap.competitors)}
    if not _numbers(text) <= allowed_numbers:
        return None
    # Any brand it names must be one these answers name (or the brand itself).
    if any(m.kind == "competitor" and m.name not in allowed_names for m in names.mentions(text)):
        return None
    return text


def _checked_phrases(raw: object, leader_texts: list[str], leader: str, names: _Names) -> list[str]:
    """Phrases kept only if found word for word in an answer naming the leader,
    in the same sentence as the leader's name, and naming no brand themselves.
    For a tone gap (leader ""), in a negative answer, in a sentence naming the
    brand: what the answers criticise it for."""
    kept: list[str] = []
    for phrase in raw if isinstance(raw, list) else []:
        phrase = _plain(phrase, PHRASE_MAX_WORDS)
        if not phrase or names.names_any(phrase) or phrase.lower() in (k.lower() for k in kept):
            continue
        needle = phrase.lower()
        for text in leader_texts:
            flat = " ".join(text.split())
            at = flat.lower().find(needle)
            if at < 0:
                continue
            sentence = sentence_around(flat, at, at + len(needle))
            if any((m.name == leader) if leader else (m.kind == "brand") for m in names.mentions(sentence)):
                # Quoted as the answer wrote it.
                kept.append(flat[at:at + len(needle)])
                break
        if len(kept) == MAX_PHRASES:
            break
    return kept


_WORD = re.compile(r"[a-z0-9]+")
# Too common to show a topic is about these questions.
_FILLER = frozenset("about after also best does find from have help into like more most need that than their them "
                    "they this what when where which while with your good great guide page".split())


def _stems(text: str) -> set[str]:
    """Content words cut to five letters, so "watercolour" meets "watercolor"
    and "blending" meets "blends"."""
    return {w[:5] for w in _WORD.findall(text.lower()) if len(w) >= 4 and w not in _FILLER}


def _checked_page_topic(text: object, gap: Gap, names: _Names) -> str | None:
    """A page subject: within its cap, no brand or competitor named, not a
    question, and sharing a content word with the questions it covers (or the
    phrases the leader is credited with), so it can't drift to a generic topic."""
    text = _plain(text, PAGE_TOPIC_MAX_WORDS)
    if text is None or "?" in text or names.names_any(text) or _numbers(text):
        return None
    text = text.rstrip(" .:;")
    covered = _stems(" ".join([*(q.prompt for q in gap.questions), *gap.credited]))
    return text[:1].upper() + text[1:] if text and _stems(text) & covered else None


def _checked_verdict(text: object, brief: ActionsBrief) -> str | None:
    text = _plain(text, VERDICT_MAX_WORDS)
    # With no gaps there's nothing to word: live, "closing them holds at 77 to 77".
    if text is None or not brief.gaps:
        return None
    allowed = {brief.score, brief.projected_low, brief.projected_high,
               brief.projected_low - brief.score, brief.projected_high - brief.score,
               *(n for g in brief.gaps for n in (g.answers, g.brand_answers, g.leader_answers, g.negative_answers,
                                                  len(g.questions)))}
    return text if _numbers(text) <= allowed else None


def apply_generated(
    brief: ActionsBrief,
    generated: dict | None,
    *,
    results: dict[str, PersonaResult],
    brand: str,
    competitors: list[Competitor],
    brand_match_names: list[str],
    context: BrandContext | None = None,
) -> ActionsBrief:
    """`brief` with each generated piece that passes its checks; the rest keep
    their fallback. Never raises on a malformed reply."""
    if not isinstance(generated, dict):
        return brief
    # Brands the answers named that aren't listed lead gaps too, so the checks
    # screen and match them like listed ones.
    listed = {c.name for c in competitors} | {brand}
    unlisted = sorted({n for r in results.values() for _, a in _answers(r) for n in a.names} - listed)
    names = _Names(brand, [*competitors, *(Competitor(name=n, match_names=[]) for n in unlisted)],
                   brand_match_names, context)
    by_id = {e.get("id"): e for e in generated.get("gaps") or [] if isinstance(e, dict)}
    gaps = []
    for gap in brief.gaps:
        entry = by_id.get(gap.id) or {}
        leader_texts = _quoted_answers(results[gap.persona_id], gap)
        persona_names = {n for _, a in _answers(results[gap.persona_id]) for n in a.names}
        statement = _checked_statement(entry.get("statement"), gap, persona_names, names)
        label = _plain(entry.get("label"), LABEL_MAX_WORDS)
        label = label if label and not names.names_any(label) else None
        update: dict = {"credited": _checked_phrases(entry.get("credited"), leader_texts, gap.leader, names)}
        # Checked against the credited phrases just kept, never the raw reply.
        update["page_topic"] = _checked_page_topic(entry.get("pageTopic"), gap.model_copy(update=update), names)
        # Statement and label are one voice: both pass, or both stay plain.
        if statement and label:
            update.update(statement=statement, label=label, generated=True)
        gaps.append(gap.model_copy(update=update))

    update = {"gaps": gaps, "actions": _plan(gaps, brief.media)}
    if verdict := _checked_verdict(generated.get("verdict"), brief):
        update.update(verdict=verdict, verdict_generated=True)
    if brief.media.available:
        wanted = {pid for pid in results}
        topics = []
        for entry in generated.get("topics") or []:
            if not isinstance(entry, dict) or entry.get("personaId") not in wanted:
                continue
            kept = []
            for topic in entry.get("topics") or []:
                topic = _plain(topic, TOPIC_MAX_WORDS)
                if topic and not names.names_any(topic) and topic.lower() not in (k.lower() for k in kept):
                    kept.append(topic)
            if kept:
                topics.append(PersonaTopics(persona_id=entry["personaId"], topics=kept[:MAX_TOPICS]))
                wanted.discard(entry["personaId"])
        update["topics"] = topics
    return brief.model_copy(update=update)

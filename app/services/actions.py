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
    Sentiment,
    SitelistEntry,
    Sources,
)
from app.services import aggregation, inventory
from app.services.scoring import BrandContext, compute_visibility_score, find_mentions, sentence_around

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


def _questions(result: PersonaResult, leader: str) -> list[GapQuestion]:
    """The persona's questions with at least one answer naming the leader and
    not the brand: what one page on the brand's site should cover."""
    out = []
    for ex in result.exchanges:
        answers = aggregation.exchange_answers(ex)
        if any(not a.mentioned and leader in a.names for a in answers):
            out.append(GapQuestion(prompt=ex.prompt, answers=len(answers),
                                   leader_answers=sum(1 for a in answers if leader in a.names),
                                   brand_answers=sum(1 for a in answers if a.mentioned)))
    return out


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


def fallback_statement(persona: str, leader: str, leader_n: int, brand_n: int, total: int) -> str:
    return f"Buyers like {persona} hear {leader} in {leader_n} of {total} answers, and you in {brand_n}."


def fallback_verdict(gaps: list[Gap], strongest: list[str], titles: dict[str, str], score: int,
                     projected_low: int, projected_high: int) -> str:
    lead = f"You lead with {_and([titles.get(p, p) for p in strongest])}. " if strongest else ""
    if not gaps:
        return lead + "No listed competitor is named more often than you with any persona."
    closing = "this gap" if len(gaps) == 1 else f"these {len(gaps)} gaps"
    return (lead + f"A competitor is named more often than you with {_and([g.persona for g in gaps])}. "
            f"Closing {closing} is worth {projected_low - score} to {projected_high - score} points of Visibility.")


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
            title = (f"Publish a page on: {gap.page_topic}" if gap.page_topic
                     else f"Publish a page covering the {n} question{'s' if n != 1 else ''} {gap.leader} wins")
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
            questions=_questions(results[pid], leader.name),
            targets=_targets(sources, pid, leader.name),
            worth_low=low - low_prev, worth_high=high - high_prev,
        ))
        low_prev, high_prev = low, high

    media = build_media_plan(sitelist, market)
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


def _leader_answers(result: PersonaResult, leader: str) -> list[str]:
    """Texts of the persona's answers that name the leader and not the brand."""
    return [t for _, a in _answers(result) if not a.mentioned and leader in a.names and (t := _text(a))]


def generation_input(brief: ActionsBrief, results: dict[str, PersonaResult], personas: list[PersonaIn]) -> dict:
    """What the insights call is given to word Actions: the computed numbers and
    real answers only, so its words can be checked against them."""
    titles = {p.id: p.title for p in personas}
    out = {
        "visibilityToday": brief.score,
        "projectedIfGapsClose": f"{brief.projected_low} to {brief.projected_high}",
        "personasYouLead": [titles.get(p, p) for p in brief.strongest],
        "gaps": [
            {"id": g.id, "persona": g.persona, "leader": g.leader,
             "answersNamingLeader": f"{g.leader_answers} of {g.answers}",
             "answersNamingYou": f"{g.brand_answers} of {g.answers}",
             "worthIfClosed": f"{g.worth_low} to {g.worth_high} points",
             "questionsLeaderWins": [q.prompt for q in g.questions],
             "answersNamingLeaderNotYou": _leader_answers(results[g.persona_id], g.leader)[:_EVIDENCE_ANSWERS]}
            for g in brief.gaps
        ],
    }
    if brief.media.available:
        out["topicPersonas"] = [{"id": p.id, "persona": p.title} for p in personas if p.id in results]
    return out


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
    allowed_numbers = {gap.answers, gap.brand_answers, gap.leader_answers, *(c.answers for c in gap.competitors)}
    if not _numbers(text) <= allowed_numbers:
        return None
    # Any brand it names must be one these answers name (or the brand itself).
    if any(m.kind == "competitor" and m.name not in allowed_names for m in names.mentions(text)):
        return None
    return text


def _checked_phrases(raw: object, leader_texts: list[str], leader: str, names: _Names) -> list[str]:
    """Phrases kept only if found word for word in an answer naming the leader,
    in the same sentence as the leader's name, and naming no brand themselves."""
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
            if any(m.name == leader for m in names.mentions(sentence)):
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
    if text is None:
        return None
    allowed = {brief.score, brief.projected_low, brief.projected_high,
               brief.projected_low - brief.score, brief.projected_high - brief.score,
               *(n for g in brief.gaps for n in (g.answers, g.brand_answers, g.leader_answers))}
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
    names = _Names(brand, competitors, brand_match_names, context)
    by_id = {e.get("id"): e for e in generated.get("gaps") or [] if isinstance(e, dict)}
    gaps = []
    for gap in brief.gaps:
        entry = by_id.get(gap.id) or {}
        leader_texts = _leader_answers(results[gap.persona_id], gap.leader)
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

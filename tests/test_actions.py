"""Actions: gap selection, what closing a gap is worth, evidence, targets, plan
and media plan. All deterministic; the worth must agree with the headline
functions the Visibility Score itself comes from."""
from app.models import (
    AnswerSample,
    Competitor,
    PersonaExchange,
    PersonaIn,
    PersonaResult,
    ResponsePart,
    Sentiment,
    SitelistEntry,
    SourceIntel,
    Sources,
)
from app.services import actions, aggregation, inventory

BRAND = "Acme"
COMPETITORS = [Competitor(name="Rival", match_names=[]), Competitor(name="Other", match_names=[])]
PERSONAS = [PersonaIn(id=f"p{i}", title=f"Persona {i}", role="r", pains="x", criteria="y") for i in range(1, 6)]
NO_SOURCES = Sources(citations=[], publishers=[], communities=[])


def answer(*names: str, sentiment=Sentiment.positive, text: str | None = None) -> AnswerSample:
    """An answer naming `names` in order; the brand's rank is its position."""
    mentioned = BRAND in names
    rank = names.index(BRAND) + 1 if mentioned else None
    parts = [ResponsePart(text=text or ", ".join(names) or "No names.", kind="normal")]
    return AnswerSample(mentioned=mentioned, sentiment=sentiment if mentioned else Sentiment.neutral, rank=rank,
                        vis=100 if rank == 1 else (80 if rank else 0), names=list(names), parts=parts)


def persona(*prompts: list[AnswerSample]) -> PersonaResult:
    exchanges = []
    for i, samples in enumerate(prompts):
        shown = samples[0]
        exchanges.append(PersonaExchange(prompt=f"question {i}?", mentioned=shown.mentioned, sentiment=shown.sentiment,
                                         rank=shown.rank, vis=shown.vis, quote="", parts=shown.parts, samples=samples))
    first = exchanges[0]
    return PersonaResult(prompt=first.prompt, mentioned=any(e.mentioned for e in exchanges), sentiment=first.sentiment,
                         vis=0, rank=None, quote="", parts=first.parts, exchanges=exchanges, opportunity="High")


def build(results, sources=NO_SOURCES, sitelist=(), market="Singapore"):
    return actions.build_actions(results=results, personas=PERSONAS, brand=BRAND, competitors=COMPETITORS,
                                 sources=sources, sitelist=list(sitelist), market=market)


def headline(results, sources=NO_SOURCES) -> int:
    products = aggregation.build_products(results, BRAND, COMPETITORS)
    breakdown = aggregation.build_score_breakdown(results, products, BRAND, sources)
    return aggregation.headline_breakdown(breakdown, has_sources=bool(aggregation.measured_sources(sources))).score


RESULTS = {
    # Brand leads: not a gap.
    "p1": persona([answer(BRAND, "Rival"), answer(BRAND), answer("Rival", BRAND)]),
    # Rival named in 3 of 3, brand in none: the biggest gap.
    "p2": persona([answer("Rival", "Other"), answer("Rival", text="Rival has a rooftop bar."), answer("Rival")]),
    # Other leads by one.
    "p3": persona([answer("Other", BRAND), answer("Other"), answer("Rival")]),
}


def test_gaps_are_personas_a_competitor_leads_biggest_lead_first():
    brief = build(RESULTS)
    assert [(g.persona_id, g.leader, g.leader_answers, g.brand_answers, g.answers) for g in brief.gaps] == [
        ("p2", "Rival", 3, 0, 3), ("p3", "Other", 2, 1, 3)]
    assert brief.strongest == ["p1"]
    assert [c.name for c in brief.gaps[0].competitors] == ["Rival", "Other"]
    assert brief.gaps[0].statement == "Buyers like Persona 2 hear Rival in 3 of 3 answers on 1 of their questions, and you in 0."
    assert not brief.gaps[0].generated and brief.gaps[0].label == "Persona 2"


def test_a_question_lost_inside_a_persona_the_brand_leads_is_a_gap():
    # Live (Acrobat): it led every persona overall, yet was in 0 of 6 answers on
    # one question. Summed per persona, that loss was invisible.
    results = {"p1": persona(
        [answer(BRAND), answer(BRAND, "Rival"), answer(BRAND)],
        [answer(BRAND), answer(BRAND), answer(BRAND, "Other")],
        [answer("Rival", "Other"), answer("Rival"), answer("Other")],   # lost: Acme in none
    )}
    [gap] = build(results).gaps
    assert (gap.kind, gap.leader, [q.prompt for q in gap.questions]) == ("named_instead", "Rival", ["question 2?"])
    # Counted over the lost question, not the whole persona.
    assert (gap.leader_answers, gap.brand_answers, gap.answers) == (2, 0, 3)
    assert gap.worth_high > 0 and build(results).strongest == []


def test_a_brand_not_on_the_list_can_lead_a_gap():
    results = {"p1": persona([answer("ilovepdf"), answer("ilovepdf", "Rival"), answer("ilovepdf")])}
    [gap] = build(results).gaps
    assert (gap.leader, gap.leader_answers) == ("ilovepdf", 3)
    assert [c.name for c in gap.competitors] == ["ilovepdf", "Rival"]


def test_one_odd_answer_is_not_a_gap_but_being_in_none_is():
    tied = {"p1": persona([answer(BRAND), answer("Rival"), answer("Other")])}       # Rival 1, Acme 1
    assert build(tied).gaps == []
    absent = {"p1": persona([answer("Rival"), answer("Other"), answer("Third")])}   # Acme in none
    assert [g.leader for g in build(absent).gaps] == ["Rival"]
    nothing_named = {"p1": persona([answer(), answer(), answer()])}                 # measures nothing
    assert build(nothing_named).gaps == []


def neg(*names, text=None):
    return answer(*names, sentiment=Sentiment.negative, text=text)


def test_negative_answers_are_a_tone_gap_once_they_are_a_pattern():
    # 2 of 6 answers naming Acme are negative: a third, so a gap, listed after
    # the named-instead gaps whatever its points.
    results = {**RESULTS, "p4": persona([neg(BRAND), neg(BRAND, "Rival"), answer(BRAND)], [answer(BRAND)] * 3)}
    brief = build(results)
    [tone] = [g for g in brief.gaps if g.kind == "tone"]
    assert brief.gaps[-1] is tone and (tone.negative_answers, tone.answers, tone.leader) == (2, 6, "")
    assert [q.prompt for q in tone.questions] == ["question 0?"] and tone.questions[0].negative_answers == 2
    assert tone.evidence.prompt == "question 0?" and tone.targets == []
    assert tone.statement == "2 of the 6 answers to Persona 4 that name you describe you negatively."
    assert tone.worth_high >= tone.worth_low >= 0
    assert brief.projected_high == sum(g.worth_high for g in brief.gaps) + brief.score
    assert any(a.channel == "AEO" and a.gap_id == tone.id for a in brief.actions)
    # One unlucky answer is not a pattern.
    once = {"p1": persona([neg(BRAND), answer(BRAND), answer(BRAND)], [answer(BRAND)] * 3)}
    assert [g for g in build(once).gaps if g.kind == "tone"] == []


def test_counts_agree_with_presence():
    brief = build(RESULTS)
    for gap in brief.gaps:
        assert (gap.brand_answers, gap.answers) == aggregation.mention_counts({gap.persona_id: RESULTS[gap.persona_id]})


def test_at_most_three_gaps():
    results = {f"p{i}": persona([answer("Rival"), answer("Rival", "Other")]) for i in range(1, 6)}
    assert len(build(results).gaps) == actions.MAX_GAPS


def test_worth_is_the_headline_recomputed_and_the_steps_add_up():
    brief = build(RESULTS)
    assert brief.score == headline(RESULTS)
    assert brief.projected_low == brief.score + sum(g.worth_low for g in brief.gaps)
    assert brief.projected_high == brief.score + sum(g.worth_high for g in brief.gaps)
    assert 0 < brief.projected_low <= brief.projected_high

    # Closing p2 in full by hand: the brand named in all three answers at its
    # median position (#1, #1, #2, #2 -> 1.5, rounded half up like every
    # score) and its usual tone gives the first step's high end.
    assert (brief.assumed_rank, brief.assumed_sentiment) == (2, Sentiment.positive)
    closed = dict(RESULTS)
    closed["p2"] = persona([answer("Rival", BRAND, "Other"), answer("Rival", BRAND), answer("Rival", BRAND)])
    assert brief.gaps[0].worth_high == headline(closed) - brief.score


def test_the_input_results_are_not_changed():
    before = [a.model_dump() for a in aggregation.all_answers(RESULTS)]
    build(RESULTS)
    assert [a.model_dump() for a in aggregation.all_answers(RESULTS)] == before


def test_a_brand_never_named_is_assumed_second_and_neutral():
    results = {"p1": persona([answer("Rival"), answer("Rival", "Other")])}
    brief = build(results)
    assert (brief.assumed_rank, brief.assumed_sentiment) == (actions.DEFAULT_RANK, actions.DEFAULT_SENTIMENT)
    assert brief.score == 0 and brief.projected_high > 0


def test_evidence_is_a_stored_answer_naming_the_leader_and_not_the_brand():
    # The shown answer names the brand; the second answer is the evidence.
    results = {"p1": persona([answer(BRAND), answer("Rival", text="Rival is the one to pick."), answer("Rival")])}
    evidence = build(results).gaps[0].evidence
    assert evidence.prompt == "question 0?"
    assert "".join(p.text for p in evidence.parts) == "Rival is the one to pick."


def test_old_results_without_samples_still_work():
    legacy = persona([answer("Rival")])
    legacy.exchanges[0].samples = []
    legacy.exchanges[0].parts = [ResponsePart(text="Rival", kind="competitor", name="Rival")]
    brief = build({"p1": legacy})
    assert brief.gaps[0].leader == "Rival" and brief.gaps[0].evidence.parts[0].text == "Rival"


def _source(domain, persona_ids, *, gap="competitor-owned", rivals=("Rival", "Other"), origin="independent"):
    return SourceIntel(domain=domain, url=f"https://{domain}/page", title=f"{domain} guide", category="PUBLISHER",
                       influence="", cited=1, keywords=[], personas=[], persona_ids=list(persona_ids),
                       competitors=list(rivals), visibility="Not visible" if gap else "Visible",
                       competitor_mentions={r: 2 for r in rivals},
                       competitor_evidence={r: f"{r} is great on {domain}" for r in rivals}, gap=gap, origin=origin)


def test_a_page_naming_only_the_leader_is_no_target():
    # Live: "Best iPad screen protector for drawing on <app>" named only the leader.
    sources = Sources(citations=[], publishers=[], communities=[], source_intel=[
        _source("protector.example", ["p2"], rivals=("Rival",)), _source("compare.example", ["p2"])])
    assert [t.domain for g in build(RESULTS, sources=sources).gaps for t in g.targets
            if g.leader == "Rival"] == ["compare.example"]


def test_targets_name_the_leader_not_the_brand_own_persona_first():
    sources = Sources(citations=[], publishers=[], communities=[], source_intel=[
        _source("wide.example", ["p1", "p3"]),
        _source("own.example", ["p2"]),
        _source("visible.example", ["p2"], gap=None),
        _source("otherrival.example", ["p2"], rivals=("Other",)),
    ])
    gap = build(RESULTS, sources=sources).gaps[0]
    assert [(t.domain, t.surfaced_by_persona, t.reach) for t in gap.targets] == [
        ("own.example", True, 1), ("wide.example", False, 2)]
    assert gap.targets[0].passage == "Rival is great on own.example"


def test_plan_has_fixed_wording_in_gap_order():
    sources = Sources(citations=[], publishers=[], communities=[], source_intel=[_source("own.example", ["p2"])])
    brief = build(RESULTS, sources=sources, market="Peru")
    assert [(a.id, a.channel) for a in brief.actions] == [("g1-aeo", "AEO"), ("g1-geo1", "GEO"), ("g2-aeo", "AEO")]
    # A topic, never one buyer's question copied; plain until one is generated.
    assert brief.actions[0].title == "Publish a page covering the 1 question Rival wins"
    assert [q.prompt for q in brief.gaps[0].questions] == ["question 0?"]
    assert brief.actions[1].title == "Get named on own.example: own.example guide"


def _entry(name, questions, persona_ids, ads_txt=None, sellers=()):
    return SitelistEntry(name=name, category="News", score=None, inventory=[], availability="Unknown", cpm="—",
                         buyable=False, questions=questions, persona_ids=persona_ids, ads_txt=ads_txt,
                         sellers=list(sellers))


SITES = {
    "asiaone.com": {"domain": "asiaone.com", "creative": {"Banner": {"bidRequests": 30000000, "cpmMin": 0.42,
                                                                      "cpmMax": 0.84}}},
    "sethlui.com": {"domain": "sethlui.com", "creative": {"Banner": {"bidRequests": 4000000, "cpmMin": 0.16,
                                                                      "cpmMax": 0.32}}},
}


def test_media_plan_tiers_surfaced_sites_by_what_was_measured(monkeypatch):
    monkeypatch.setattr(inventory, "load_sites", lambda: SITES)
    sitelist = [
        _entry("sethlui.com", 1, ["p1"]), _entry("asiaone.com", 2, ["p1", "p2"], ads_txt="sells"),
        _entry("runblog.example", 1, ["p2"], ads_txt="sells", sellers=["Raptive", "Google"]),
        _entry("bigblog.example", 3, ["p1"], ads_txt="sells", sellers=["Google"]),
        _entry("forum.example", 2, [], ads_txt="none"), _entry("blocked.example", 1, [], ads_txt="unknown"),
        _entry("old.example", 1, []),
    ]
    media = actions.build_media_plan(sitelist, "Singapore")
    assert media.available
    # In the inventory wins over ads.txt: it has the rates.
    assert [(s.domain, s.questions, s.cpm_min, s.bid_requests) for s in media.sites] == [
        ("asiaone.com", 2, 0.42, 30000000), ("sethlui.com", 1, 0.16, 4000000)]
    assert [(s.domain, s.sellers) for s in media.programmatic] == [
        ("bigblog.example", ["Google"]), ("runblog.example", ["Raptive", "Google"])]
    assert media.not_programmatic == ["forum.example"]
    # Unread or never checked is not "doesn't sell".
    assert media.unchecked == ["blocked.example", "old.example"]
    brief = build(RESULTS, sitelist=sitelist)
    assert brief.actions[-1].channel == "Programmatic" and "4 sites" in brief.actions[-1].title


def test_media_plan_says_when_nothing_found_sells_ads(monkeypatch):
    monkeypatch.setattr(inventory, "load_sites", lambda: SITES)
    media = actions.build_media_plan([_entry("forum.example", 2, [], ads_txt="none")], "Singapore")
    assert media.available and not media.sites and not media.programmatic and "sell ads programmatically" in media.note
    assert all(a.channel != "Programmatic"
               for a in build(RESULTS, sitelist=[_entry("forum.example", 2, [], ads_txt="none")]).actions)


def test_outside_the_inventory_market_only_ads_txt_tiers_show(monkeypatch):
    monkeypatch.setattr(inventory, "load_sites", lambda: SITES)
    sitelist = [_entry("asiaone.com", 2, [], ads_txt="sells", sellers=["Google"]), _entry("x.example", 1, [])]
    media = actions.build_media_plan(sitelist, "Kenya")
    # ads.txt everywhere; the Singapore inventory's rates never leak into another market.
    assert media.available and media.sites == [] and media.inventory_note == actions.INVENTORY_NOTE
    assert [s.domain for s in media.programmatic] == ["asiaone.com"] and media.inventory_as_of is None
    assert build(RESULTS, sitelist=sitelist, market="Kenya").actions[-1].channel == "Programmatic"
    assert actions.build_media_plan(sitelist, "Singapore").inventory_note is None


# ── Generated wording: kept only when it passes every check ─────────

WORDED = {
    # p2: Rival named in 3 of 3 answers, Acme in 0. p3: Other 2 of 3, Acme 1.
    "p2": persona([answer("Rival", "Other", text="Rival has a late rooftop bar. Other is cheaper."),
                   answer("Rival", text="Rival is calm and adults-only at night."), answer("Rival")]),
    "p3": persona([answer("Other", BRAND), answer("Other"), answer("Rival")]),
}


def apply(generated, results=WORDED, brief=None, **kw):
    brief = brief or build(results, market="Kenya")
    return actions.apply_generated(brief, generated, results=results, brand=BRAND, competitors=COMPETITORS,
                                   brand_match_names=[BRAND], **kw)


def gap_entry(**fields):
    return {"gaps": [{"id": "g1", "label": "Evenings out", "credited": [],
                      "statement": "Couples are sent to Rival for late, adults-only evenings, in 3 of 3 answers.",
                      **fields}], "verdict": ""}


def test_a_statement_and_label_that_pass_replace_the_fallback():
    gap = apply(gap_entry()).gaps[0]
    assert gap.generated and gap.label == "Evenings out"
    assert gap.statement == "Couples are sent to Rival for late, adults-only evenings, in 3 of 3 answers."


def test_a_statement_with_a_number_it_was_not_given_is_rejected_with_its_label():
    fallback = build(WORDED, market="Kenya").gaps[0]
    gap = apply(gap_entry(statement="Rival wins 9 of 12 answers with couples.")).gaps[0]
    assert not gap.generated and (gap.statement, gap.label) == (fallback.statement, fallback.label)


def test_a_statement_naming_a_competitor_these_answers_never_name_is_rejected():
    results = {"p1": persona([answer("Rival"), answer("Rival")])}
    assert not apply(gap_entry(statement="Couples hear Other and Rival instead."), results=results).gaps[0].generated
    assert apply(gap_entry(statement="Couples hear Rival instead."), results=results).gaps[0].generated


def test_stock_phrasing_em_dashes_overlong_text_and_named_labels_are_rejected():
    for bad in ({"statement": "Rival offers a seamless evening."}, {"statement": "Rival wins — every time."},
                {"statement": " ".join(["word"] * (actions.STATEMENT_MAX_WORDS + 1))},
                {"label": "Acme evenings"}, {"label": "rival nights"}, {"label": "one two three four"}):
        assert not apply(gap_entry(**bad)).gaps[0].generated, bad


def test_credited_phrases_must_be_copied_from_a_leader_sentence():
    gap = apply(gap_entry(credited=[
        "late ROOFTOP bar",     # in a sentence naming Rival: kept, as the answer wrote it
        "is cheaper",           # its sentence names Other, not the leader
        "infinity pool",        # in no answer
        "Rival is calm",        # names a brand itself
        "adults-only at night",
    ])).gaps[0]
    assert gap.credited == ["late rooftop bar", "adults-only at night"]


def test_a_page_several_gaps_target_is_one_geo_action_closing_all_of_them():
    # Rival leads both personas; both gaps list the same page naming it.
    results = {"p1": persona([answer("Rival"), answer("Rival")]), "p2": persona([answer("Rival"), answer("Rival", BRAND)])}
    sources = Sources(citations=[], publishers=[], communities=[], source_intel=[_source("own.example", ["p2"])])
    brief = build(results, sources=sources, market="Peru")
    assert [len(g.targets) for g in brief.gaps] == [1, 1]  # each gap still shows it
    [geo] = [a for a in brief.actions if a.channel == "GEO"]
    assert geo.gap_ids == [g.id for g in brief.gaps] and geo.gap_id == brief.gaps[0].id


def test_the_page_topic_covers_the_questions_the_leader_wins_with_counts():
    # p1: question 0 is won by Rival (2 of 2, Acme 0); question 1 is Acme's alone.
    results = {"p1": persona([answer("Rival"), answer("Rival", "Other")], [answer(BRAND)])}
    [q] = build(results, market="Kenya").gaps[0].questions
    assert (q.prompt, q.answers, q.leader_answers, q.brand_answers) == ("question 0?", 2, 2, 0)


def test_a_page_topic_titles_the_aeo_action_only_if_it_passes():
    credited = ["late rooftop bar"]
    ok = apply(gap_entry(credited=credited, pageTopic="late rooftop bars for couples."))
    assert ok.gaps[0].page_topic == "Late rooftop bars for couples"
    assert ok.actions[0].title == "Publish a page on: Late rooftop bars for couples"
    for bad in ("Which rooftop bar is best for couples?",  # a question, not a subject
                "Rival-style rooftop evenings",            # names a competitor
                "Acme rooftop evenings",                   # names the brand
                "Top 5 late rooftop bars",                 # a number nobody counted
                "Spa weekends and wellness retreats",      # shares no word with the questions or credited phrases
                "A seamless late rooftop night out",       # stock phrasing
                " ".join(["rooftop"] * (actions.PAGE_TOPIC_MAX_WORDS + 1))):
        out = apply(gap_entry(credited=credited, pageTopic=bad))
        assert out.gaps[0].page_topic is None, bad
        assert out.actions[0].title == "Publish a page covering the 1 question Rival wins", bad


def test_a_tone_gaps_phrases_are_quoted_from_its_negative_answers():
    results = {"p1": persona([neg(BRAND, text="Acme blocks you after one file. Rival is free."),
                              neg(BRAND, text="Acme is pricey for students."), answer(BRAND)])}
    brief = build(results, market="Kenya")
    [tone] = brief.gaps
    out = actions.apply_generated(brief, {"gaps": [{"id": tone.id, "label": "Student pricing", "statement":
                                                    "2 of 3 answers call you pricey for students.",
                                                    "credited": ["blocks you after one file", "is free",
                                                                 "pricey for students"]}], "verdict": ""},
                                  results=results, brand=BRAND, competitors=COMPETITORS, brand_match_names=[BRAND])
    gap = out.gaps[0]
    # "is free" sits in a sentence naming Rival, not Acme.
    assert gap.credited == ["blocks you after one file", "pricey for students"]
    assert gap.generated and gap.statement.startswith("2 of 3")


def test_with_no_gaps_the_verdict_is_never_generated():
    results = {"p1": persona([answer(BRAND)] * 3)}
    brief = build(results, market="Kenya")
    assert brief.gaps == [] and "No brand beats you" in brief.verdict
    out = actions.apply_generated(brief, {"gaps": [], "verdict": "Closing them holds at 100 to 100."},
                                  results=results, brand=BRAND, competitors=COMPETITORS, brand_match_names=[BRAND])
    assert not out.verdict_generated


def test_the_verdict_may_only_use_given_numbers():
    brief = build(WORDED, market="Kenya")
    assert brief.verdict and not brief.verdict_generated  # the plain fallback
    ok = apply({"gaps": [], "verdict": f"Rival owns couples; closing two gaps lifts you from {brief.score}."})
    assert ok.verdict_generated
    assert not apply({"gaps": [], "verdict": "Closing the gaps adds 40 points."}).verdict_generated


def test_topics_in_every_market_screened_for_names(monkeypatch):
    monkeypatch.setattr(inventory, "load_sites", lambda: SITES)
    brief = build(WORDED, market="Kenya")
    generated = {"gaps": [], "verdict": "", "topics": [
        {"personaId": "p2", "topics": ["date night ideas", "Rival deals", "rooftop bars", "date night ideas",
                                       "a topic far too many words long"]},
        {"personaId": "nope", "topics": ["x"]},
    ]}
    out = apply(generated, brief=brief)
    assert [(t.persona_id, t.topics) for t in out.topics] == [("p2", ["date night ideas", "rooftop bars"])]
    # An older report's plan without one (available=False) still asks for none.
    no_plan = brief.model_copy(update={"media": brief.media.model_copy(update={"available": False})})
    assert apply(generated, brief=no_plan).topics == []


def test_a_malformed_reply_leaves_the_brief_as_it_was():
    brief = build(WORDED, market="Kenya")
    for junk in (None, [], "text", {"gaps": "x"}, {"gaps": [None, {"id": 3}], "verdict": 5, "topics": "x"}):
        assert apply(junk, brief=brief) == brief, junk


def test_the_model_is_given_counts_and_real_answers_only():
    brief = build(WORDED, market="Kenya")
    given = actions.generation_input(brief, WORDED, PERSONAS)
    first = given["gaps"][0]
    assert first["answersNamingLeader"] == "3 of 3" and first["answersNamingYou"] == "0 of 3"
    assert first["answersNamingLeaderNotYou"][0] == "Rival has a late rooftop bar. Other is cheaper."
    assert [p["id"] for p in given["topicPersonas"]] == ["p2", "p3"]


def test_the_competitors_tab_lists_the_same_gaps_with_the_same_counts():
    from app.services import insights_gen
    results = {**RESULTS, "p4": persona([neg(BRAND), neg(BRAND), answer(BRAND)])}
    brief = build(results)
    assert actions.diagnosis_gaps(brief) == [
        "Persona 2: Rival in 3 of 3 answers, you in 0",
        "Persona 3: Other in 2 of 3 answers, you in 1",
        "Persona 4: 2 of 3 answers naming you are negative",
    ]
    # With an Actions brief the insights model writes no gap list of its own.
    assert "gaps" not in insights_gen._schema(True)["properties"] and "gaps" in insights_gen._schema(False)["properties"]

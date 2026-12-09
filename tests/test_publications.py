"""Relevant publications: what's researched is screened, and what's shown as
fact (the site exists, its formats) is measured, never taken from the model."""
from types import SimpleNamespace

import pytest

from app.models import AnswerSample, Competitor, PersonaExchange, PersonaIn, PersonaResult, ResponsePart, Sentiment, SitelistEntry
from app.services import actions, publications
from app.services import source_quality as sq

PERSONAS = [PersonaIn(id="p1", title="Event planner", role="r", pains="x", criteria="y"),
            PersonaIn(id="p2", title="Parent", role="r", pains="x", criteria="y")]
COMPETITORS = [Competitor(name="Marina Bay Sands", match_names=["MBS"])]


def _pub(name, domain, personas=("p1",), kind="Trade"):
    return {"name": name, "domain": domain, "kind": kind, "language": "English", "market": "Singapore",
            "personaIds": list(personas), "why": "Read by buyers who shortlist venues."}


@pytest.fixture
def run(monkeypatch):
    seen = {"listed": [], "pages": {}}

    async def search(**kw):
        seen["search"] = kw
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="Findings about titles.")])

    async def structured(**kw):
        return {"publications": seen["listed"]}

    async def pages(urls, **_):
        return {u: seen["pages"].get(u, sq.PageCheck(alive=False)) for u in urls}

    monkeypatch.setattr(publications, "call_web_search", search)
    monkeypatch.setattr(publications, "call_structured", structured)
    monkeypatch.setattr(publications.sq, "check_pages", pages)

    async def go(market="Singapore"):
        return await publications.research(
            api_key="k", model="m", format_model="f", industry="Integrated resorts", market=market, personas=PERSONAS,
            brand="Resorts World Sentosa", competitors=COMPETITORS, brand_names=["RWS", "Resorts World Sentosa"],
        )
    return seen, go


def _live(seen, *domains):
    for d in domains:
        seen["pages"][f"https://{d}/"] = sq.PageCheck(alive=True, text="Home")


async def test_the_research_never_sees_the_brand_or_competitors_and_names_the_market(run):
    seen, go = run
    await go()
    asked = seen["search"]["system"] + seen["search"]["user"]
    assert "Resorts World" not in asked and "Marina Bay" not in asked and "RWS" not in asked
    assert "Market: Singapore" in seen["search"]["user"] and "p1: Event planner" in seen["search"]["user"]


async def test_made_up_dead_and_entity_titles_are_dropped(run):
    seen, go = run
    seen["listed"] = [_pub("TTG Asia", "ttgasia.com"), _pub("Ghost Weekly", "ghost-weekly.example"),
                      _pub("MBS Insider", "mbs-insider.example"), _pub("Sands Weekly", "marinabaysands.com"),
                      _pub("TTG Asia again", "https://www.ttgasia.com/x")]
    _live(seen, "ttgasia.com", "mbs-insider.example", "marinabaysands.com")
    seen["pages"]["https://blocked.example/"] = sq.PageCheck(alive=None)
    kept = await go()
    # Ghost Weekly doesn't load; MBS and marinabaysands are a competitor's; the
    # second TTG is the same domain.
    assert [c.domain for c in kept] == ["ttgasia.com"]


async def test_a_blocked_site_stays_since_it_may_well_exist(run):
    seen, go = run
    seen["listed"] = [_pub("Big Daily", "bigdaily.example")]
    seen["pages"]["https://bigdaily.example/"] = sq.PageCheck(alive=None)
    assert [c.domain for c in await go()] == ["bigdaily.example"]


async def test_formats_come_only_from_the_publishers_own_advertise_page(run):
    seen, go = run
    seen["listed"] = [_pub("TTG Asia", "ttgasia.com"), _pub("Quiet Mag", "quiet.example")]
    _live(seen, "ttgasia.com", "quiet.example")
    seen["pages"]["https://ttgasia.com/media-kit"] = sq.PageCheck(
        alive=True, text="Advertorial packages, our e-newsletter and the TTG Travel Awards. Banner placements too.")
    ttg, quiet = await go()
    assert ttg.formats == ["Sponsored content", "Newsletter", "Events", "Display"]
    assert ttg.advertise_url == "https://ttgasia.com/media-kit"
    assert (quiet.formats, quiet.advertise_url) == ([], None)  # no page read: never guessed


async def test_six_titles_covering_as_many_personas_as_possible(run):
    seen, go = run
    seen["listed"] = [_pub(f"Trade {i}", f"trade{i}.example") for i in range(7)] + [_pub("Parents", "parents.example", ["p2"])]
    _live(seen, *(f"trade{i}.example" for i in range(7)), "parents.example")
    kept = await go()
    assert len(kept) == publications.MAX_PUBLICATIONS
    assert kept[1].domain == "parents.example"  # reaches a persona the first didn't


async def test_overlong_or_unknown_fields_are_cleaned(run):
    seen, go = run
    seen["listed"] = [{**_pub("TTG Asia", "ttgasia.com", ["p1", "p9"]), "why": " ".join(["word"] * 30)}]
    _live(seen, "ttgasia.com")
    [c] = await go()
    assert c.persona_ids == ["p1"] and c.why == ""


def _answer(text):
    return AnswerSample(mentioned=False, sentiment=Sentiment.neutral, rank=None, vis=0, names=[],
                        parts=[ResponsePart(text=text, kind="normal")])


def test_what_the_run_measured_is_attached_and_labelled_apart():
    c = publications.Candidate(name="TTG Asia", domain="ttgasia.com", kind="Trade", language="English",
                               market="Singapore", why="Read by venue buyers.", persona_ids=["p1"])
    samples = [_answer("TTG Asia rates it highly."), _answer("Nothing here."), _answer("See ttg asia coverage."), _answer("TTGAsia is a typo.")]
    ex = PersonaExchange(prompt="q", mentioned=False, sentiment=Sentiment.neutral, rank=None, vis=0, quote="",
                         parts=[], samples=samples)
    results = {"p1": PersonaResult(prompt="q", mentioned=False, sentiment=Sentiment.neutral, vis=0, rank=None, quote="",
                                   parts=[], exchanges=[ex], opportunity="High")}
    sitelist = [SitelistEntry(name="ttgasia.com", category="News", score=None, inventory=[], availability="Unknown",
                              cpm="—", buyable=False, questions=2, persona_ids=["p2"])]
    [pub], note = actions.publications_for([c], sitelist=sitelist, results=results, market="Singapore")
    assert pub.persona_ids == ["p1"] and pub.found_by_persona_ids == ["p2"] and pub.questions == 2
    assert pub.named_in_answers == 2  # the brand matcher: any case, whole words only
    assert note is None
    assert actions.publications_for(None, sitelist=[], results=results, market="Singapore") == ([], actions.PUBLICATIONS_FAILED)
    assert actions.publications_for([], sitelist=[], results=results, market=None)[1] == actions.PUBLICATIONS_NO_MARKET


@pytest.mark.parametrize("raw, shown", [
    ("Read by venue buyers.", "Read by venue buyers."),
    ("Read by parents — weekend plans.", "Read by parents, weekend plans."),
    ("Singapore's top parenting site for weekend plans. It also runs events, giveaways and a newsletter every week.",
     "Singapore's top parenting site for weekend plans."),
    ("Singapore's most read family guide to weekend outings, with listings of every indoor play area and attraction in town",
     "Singapore's most read family guide to weekend outings."),
    (" ".join(["word"] * 30), ""),
])
def test_an_overlong_reason_is_cut_at_a_break_never_mid_clause(raw, shown):
    assert publications._why(raw) == shown

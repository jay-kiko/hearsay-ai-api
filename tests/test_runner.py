"""Job orchestration: grounding overlaps the persona phase, and a job that
delivers nothing stops its grounding and refunds the use."""
import asyncio

import pytest

from app import runner
from app.job_store import JobStore
from app.models import AnalysisRequest, PersonaResult, Sentiment, Sources


def _request():
    persona = {"id": "p1", "title": "T", "role": "r", "pains": "p", "criteria": "c"}
    return AnalysisRequest(brand="B", industry="i", accessCode="AAAA-BBBB", personas=[persona], prompts={"p1": ["q"]})


class _Refunds:
    def __init__(self):
        self.refunded, self.finished, self.saved = [], [], []

    async def save_report(self, summary, body):
        self.saved.append((summary, body))
        return True

    async def refund(self, job_id):
        self.refunded.append(job_id)

    async def finish(self, job_id):
        self.finished.append(job_id)


@pytest.fixture(autouse=True)
def no_publication_research(monkeypatch):
    """Unit tests never call the API: the research returns no titles unless a
    test sets its own."""
    async def none(**_):
        return []
    monkeypatch.setattr(runner.publications, "research", none)


@pytest.fixture
def store(monkeypatch):
    codes = _Refunds()
    monkeypatch.setattr(runner, "get_code_store", lambda: codes)
    return codes


async def test_grounding_starts_before_personas_finish(monkeypatch, store):
    order = []
    persona_gate = asyncio.Event()

    async def slow_persona(**_):
        order.append("persona start")
        await persona_gate.wait()
        return PersonaResult(prompt="q", mentioned=False, sentiment=Sentiment.neutral, vis=0, rank=None, quote="",
                             parts=[], exchanges=[], opportunity="Critical Gap")

    async def grounding(**_):
        order.append("grounding start")
        persona_gate.set()
        return Sources(citations=[], publishers=[], communities=[]), []

    async def insights(**_):
        from app.models import CompetitorDiagnosis
        return CompetitorDiagnosis(rival_wins=[], brand_wins=[], gaps=[]), [], None

    monkeypatch.setattr(runner, "run_persona", slow_persona)
    monkeypatch.setattr(runner, "run_grounding", grounding)
    monkeypatch.setattr(runner, "generate_insights", insights)
    jobs = JobStore(ttl_seconds=60)
    job = jobs.create_job(["p1"])
    await asyncio.wait_for(runner.run_job(job.job_id, _request(), jobs, "k"), timeout=2)
    assert "grounding start" in order and jobs.get(job.job_id).status.value == "complete"
    assert store.finished == [job.job_id] and not store.refunded


async def test_a_finished_job_is_saved_with_every_answer_and_a_failed_save_still_delivers(monkeypatch, store):
    from app import reports
    from app.models import AnswerSample, CompetitorDiagnosis, PersonaExchange, ResponsePart

    parts = [[ResponsePart(text="Try B", kind="brand", name="B")], [ResponsePart(text="Rival is best.", kind="normal")]]
    samples = [AnswerSample(mentioned=i == 0, sentiment=Sentiment.neutral, rank=1 if i == 0 else None, vis=70 if i == 0 else 0,
                            names=["B"] if i == 0 else [], parts=p) for i, p in enumerate(parts)]
    exchange = PersonaExchange(prompt="q", mentioned=True, sentiment=Sentiment.neutral, rank=1, vis=70, quote="Try B",
                               parts=parts[0], samples=samples)

    async def persona(**_):
        return PersonaResult(prompt="q", mentioned=True, sentiment=Sentiment.neutral, vis=35, rank=1, quote="Try B",
                             parts=parts[0], exchanges=[exchange], opportunity="High")

    async def grounding(**_):
        return Sources(citations=[], publishers=[], communities=[]), []

    async def insights(**_):
        return CompetitorDiagnosis(rival_wins=[], brand_wins=[], gaps=[]), [], None

    monkeypatch.setattr(runner, "run_persona", persona)
    monkeypatch.setattr(runner, "run_grounding", grounding)
    monkeypatch.setattr(runner, "generate_insights", insights)
    jobs = JobStore(ttl_seconds=60)
    job = jobs.create_job(["p1"])
    await runner.run_job(job.job_id, _request(), jobs, "k")
    [(summary, body)] = store.saved
    assert (summary.job_id, summary.brand, summary.personas) == (job.job_id, "B", 1)
    assert summary.visibility_score == jobs.get(job.job_id).result.overview.visibility_score
    saved = reports.unpack(body)
    assert [p.title for p in saved.personas] == ["T"] and saved.result == jobs.get(job.job_id).result
    texts = ["".join(p.text for p in a.parts) for a in saved.answers["p1"].prompts[0].answers]
    assert texts == ["Try B", "Rival is best."]  # the text the result itself leaves out

    async def broken_save(*_):
        raise OSError("disk full")

    store.save_report = broken_save
    job2 = jobs.create_job(["p1"])
    await runner.run_job(job2.job_id, _request(), jobs, "k")
    assert jobs.get(job2.job_id).status.value == "complete" and job2.job_id in store.finished


async def test_all_personas_failing_cancels_grounding_and_refunds(monkeypatch, store):
    cancelled = asyncio.Event()

    async def failing_persona(**_):
        await asyncio.sleep(0)
        raise RuntimeError("boom")

    async def grounding(**_):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(runner, "run_persona", failing_persona)
    monkeypatch.setattr(runner, "run_grounding", grounding)
    jobs = JobStore(ttl_seconds=60)
    job = jobs.create_job(["p1"])
    await runner.run_job(job.job_id, _request(), jobs, "k")
    await asyncio.sleep(0)
    assert cancelled.is_set()
    assert jobs.get(job.job_id).status.value == "error" and store.refunded == [job.job_id]
    assert store.saved == []  # nothing delivered, nothing saved


async def test_a_grounding_error_still_delivers_the_persona_results(monkeypatch, store):
    async def ok_persona(**_):
        return PersonaResult(prompt="q", mentioned=False, sentiment=Sentiment.neutral, vis=0, rank=None, quote="",
                             parts=[], exchanges=[], opportunity="Critical Gap")

    async def broken_grounding(**_):
        raise KeyError("malformed search block")

    async def insights(**_):
        from app.models import CompetitorDiagnosis
        return CompetitorDiagnosis(rival_wins=[], brand_wins=[], gaps=["a gap the model made up"]), [], None

    monkeypatch.setattr(runner, "run_persona", ok_persona)
    monkeypatch.setattr(runner, "run_grounding", broken_grounding)
    monkeypatch.setattr(runner, "generate_insights", insights)
    jobs = JobStore(ttl_seconds=60)
    job = jobs.create_job(["p1"])
    await runner.run_job(job.job_id, _request(), jobs, "k")
    done = jobs.get(job.job_id)
    assert done.status.value == "complete"
    assert done.result.sources.coverage_note.startswith("Sources couldn't be researched")
    assert store.finished == [job.job_id] and not store.refunded
    # One list of gaps: the Competitors tab shows the Actions gaps (none here),
    # never a list the insights model wrote on its own.
    assert done.result.competitor_diagnosis.gaps == []
    # Actions still comes from the persona results alone.
    assert done.result.actions is not None and done.result.actions.score == done.result.overview.visibility_score


async def test_an_actions_error_still_delivers_the_job(monkeypatch, store):
    async def ok_persona(**_):
        return PersonaResult(prompt="q", mentioned=False, sentiment=Sentiment.neutral, vis=0, rank=None, quote="",
                             parts=[], exchanges=[], opportunity="Critical Gap")

    async def grounding(**_):
        return Sources(citations=[], publishers=[], communities=[]), []

    async def insights(**_):
        from app.models import CompetitorDiagnosis
        return CompetitorDiagnosis(rival_wins=["x"], brand_wins=[], gaps=[]), [], None

    def broken_actions(**_):
        raise ZeroDivisionError("bug")

    monkeypatch.setattr(runner, "run_persona", ok_persona)
    monkeypatch.setattr(runner, "run_grounding", grounding)
    monkeypatch.setattr(runner, "generate_insights", insights)
    monkeypatch.setattr(runner, "build_actions", broken_actions)
    jobs = JobStore(ttl_seconds=60)
    job = jobs.create_job(["p1"])
    await runner.run_job(job.job_id, _request(), jobs, "k")
    done = jobs.get(job.job_id)
    assert done.status.value == "complete" and done.result.actions is None
    assert store.finished == [job.job_id] and not store.refunded


async def test_grounding_past_its_deadline_completes_without_sources(monkeypatch, store):
    async def ok_persona(**_):
        return PersonaResult(prompt="q", mentioned=False, sentiment=Sentiment.neutral, vis=0, rank=None, quote="",
                             parts=[], exchanges=[], opportunity="Critical Gap")

    async def stuck_grounding(**_):
        await asyncio.sleep(3600)

    async def insights(**_):
        from app.models import CompetitorDiagnosis
        return CompetitorDiagnosis(rival_wins=[], brand_wins=[], gaps=[]), [], None

    monkeypatch.setattr(runner, "run_persona", ok_persona)
    monkeypatch.setattr(runner, "run_grounding", stuck_grounding)
    monkeypatch.setattr(runner, "generate_insights", insights)
    monkeypatch.setattr(runner.get_settings(), "grounding_deadline_seconds", 0.05)
    jobs = JobStore(ttl_seconds=60)
    job = jobs.create_job(["p1"])
    await asyncio.wait_for(runner.run_job(job.job_id, _request(), jobs, "k"), timeout=5)
    done = jobs.get(job.job_id)
    assert done.status.value == "complete"
    assert "took too long" in done.result.sources.coverage_note
    assert store.finished == [job.job_id] and not store.refunded



def _ok_persona_result():
    return PersonaResult(prompt="q", mentioned=False, sentiment=Sentiment.neutral, vis=0, rank=None, quote="",
                         parts=[], exchanges=[], opportunity="Critical Gap")


async def _no_grounding(**_):
    return Sources(citations=[], publishers=[], communities=[]), []


async def test_insights_past_their_deadline_complete_without_them_and_say_so(monkeypatch, store):
    async def ok_persona(**_):
        return _ok_persona_result()

    async def stuck_insights(**_):
        await asyncio.sleep(3600)

    monkeypatch.setattr(runner, "run_persona", ok_persona)
    monkeypatch.setattr(runner, "run_grounding", _no_grounding)
    monkeypatch.setattr(runner, "generate_insights", stuck_insights)
    monkeypatch.setattr(runner.get_settings(), "insights_deadline_seconds", 0.05)
    jobs = JobStore(ttl_seconds=60)
    job = jobs.create_job(["p1"])
    await asyncio.wait_for(runner.run_job(job.job_id, _request(), jobs, "k"), timeout=5)
    done = jobs.get(job.job_id)
    assert done.status.value == "complete"
    assert "took too long" in done.result.insights_note
    assert done.result.radar == []
    # Actions still delivered, in its plain wording.
    assert done.result.actions is not None and not done.result.actions.verdict_generated
    # The persona results were delivered, so the use is spent, not refunded.
    assert store.finished == [job.job_id] and not store.refunded


async def test_empty_insights_are_flagged_and_real_ones_are_not(monkeypatch, store):
    from app.models import CompetitorDiagnosis, RadarCategory

    async def ok_persona(**_):
        return _ok_persona_result()

    async def empty(**_):
        return CompetitorDiagnosis(rival_wins=[], brand_wins=[], gaps=[]), [], None

    async def real(**_):
        return CompetitorDiagnosis(rival_wins=[], brand_wins=[], gaps=[]), [RadarCategory(name="Fees", score=50)], None

    monkeypatch.setattr(runner, "run_persona", ok_persona)
    monkeypatch.setattr(runner, "run_grounding", _no_grounding)
    notes = {}
    for name, insights in (("empty", empty), ("real", real)):
        monkeypatch.setattr(runner, "generate_insights", insights)
        jobs = JobStore(ttl_seconds=60)
        job = jobs.create_job(["p1"])
        await runner.run_job(job.job_id, _request(), jobs, "k")
        notes[name] = jobs.get(job.job_id).result.insights_note
    assert "couldn't be generated" in notes["empty"]
    assert notes["real"] is None


async def test_the_answer_calls_never_see_the_brand_in_the_buyer_context(monkeypatch, store):
    seen = []

    async def persona(**kw):
        seen.append(kw["buyer_context"])
        return PersonaResult(prompt="q", mentioned=False, sentiment=Sentiment.neutral, vis=0, rank=None, quote="",
                             parts=[], exchanges=[], opportunity="Critical Gap")

    async def grounding(**_):
        return runner.empty_sources("none")

    async def insights(**_):
        from app.models import CompetitorDiagnosis
        return CompetitorDiagnosis(rival_wins=[], brand_wins=[], gaps=[]), [], None

    monkeypatch.setattr(runner, "run_persona", persona)
    monkeypatch.setattr(runner, "run_grounding", grounding)
    monkeypatch.setattr(runner, "generate_insights", insights)
    request = _request().model_copy(update={
        "brand": "Disney Cruise Line", "brand_context_names": ["Disney"],
        "buyer_context": "Families and Disney fans choosing a cruise",
    })
    jobs = JobStore(ttl_seconds=60)
    job = jobs.create_job(["p1"])
    await runner.run_job(job.job_id, request, jobs, "k")
    assert seen == ["Families and fans choosing a cruise"]


async def test_the_actions_wording_is_checked_before_it_is_delivered(monkeypatch, store):
    from app.models import AnswerSample, CompetitorDiagnosis, PersonaExchange, ResponsePart

    rival = AnswerSample(mentioned=False, sentiment=Sentiment.neutral, rank=None, vis=0, names=["R"],
                         parts=[ResponsePart(text="R has a rooftop bar.", kind="normal")])
    exchange = PersonaExchange(prompt="q", mentioned=False, sentiment=Sentiment.neutral, rank=None, vis=0, quote="",
                               parts=rival.parts, samples=[rival, rival])

    async def persona(**_):
        return PersonaResult(prompt="q", mentioned=False, sentiment=Sentiment.neutral, vis=0, rank=None, quote="",
                             parts=[], exchanges=[exchange], opportunity="Critical Gap")

    seen = {}

    async def insights(**kw):
        seen.update(kw)
        return CompetitorDiagnosis(rival_wins=["x"], brand_wins=[], gaps=[]), [], {
            "gaps": [{"id": "g1", "label": "Nights out", "statement": "They hear R in 2 of 2 answers.",
                      "credited": ["rooftop bar", "infinity pool"]}],
            "verdict": "R wins 99 answers."}

    monkeypatch.setattr(runner, "run_persona", persona)
    monkeypatch.setattr(runner, "run_grounding", _no_grounding)
    monkeypatch.setattr(runner, "generate_insights", insights)
    request = AnalysisRequest(**{**_request().model_dump(by_alias=True), "competitors": [{"name": "R", "matchNames": []}]})
    jobs = JobStore(ttl_seconds=60)
    job = jobs.create_job(["p1"])
    await runner.run_job(job.job_id, request, jobs, "k")
    brief = jobs.get(job.job_id).result.actions
    assert seen["actions"]["gaps"][0]["answersNamingLeaderNotYou"] == ["R has a rooftop bar.", "R has a rooftop bar."]
    gap = brief.gaps[0]
    assert gap.generated and gap.statement == "They hear R in 2 of 2 answers." and gap.credited == ["rooftop bar"]
    assert not brief.verdict_generated  # 99 is not a number it was given


async def test_publications_reach_actions_and_a_failed_research_still_delivers(monkeypatch, store):
    from app.models import CompetitorDiagnosis
    from app.services.publications import Candidate

    async def persona(**_):
        return PersonaResult(prompt="q", mentioned=False, sentiment=Sentiment.neutral, vis=0, rank=None, quote="",
                             parts=[], exchanges=[], opportunity="Critical Gap")

    async def grounding(**_):
        return Sources(citations=[], publishers=[], communities=[]), []

    async def insights(**_):
        return CompetitorDiagnosis(rival_wins=[], brand_wins=[], gaps=[]), [], None

    seen = {}

    async def research(**kw):
        seen.update(kw)
        return [Candidate(name="Trade Weekly", domain="tradeweekly.example", kind="Trade", language="English",
                          market="Singapore", why="Read by buyers.", persona_ids=["p1"], formats=["Newsletter"])]

    monkeypatch.setattr(runner, "run_persona", persona)
    monkeypatch.setattr(runner, "run_grounding", grounding)
    monkeypatch.setattr(runner, "generate_insights", insights)
    monkeypatch.setattr(runner.publications, "research", research)
    jobs = JobStore(ttl_seconds=60)
    job = jobs.create_job(["p1"])
    await runner.run_job(job.job_id, _request(), jobs, "k")
    media = jobs.get(job.job_id).result.actions.media
    assert [p.domain for p in media.publications] == ["tradeweekly.example"] and media.publications[0].formats == ["Newsletter"]
    assert seen["brand"] == "B" and seen["market"] is None
    assert media.publications_note.startswith("No market was chosen")

    async def broken(**_):
        raise RuntimeError("search down")

    monkeypatch.setattr(runner.publications, "research", broken)
    job2 = jobs.create_job(["p1"])
    await runner.run_job(job2.job_id, _request(), jobs, "k")
    done = jobs.get(job2.job_id)
    assert done.status.value == "complete"
    assert done.result.actions.media.publications == [] and "couldn't be researched" in done.result.actions.media.publications_note

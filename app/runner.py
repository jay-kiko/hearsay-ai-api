"""Orchestrates one analysis job end to end: per-persona pipeline (concurrency
capped, retried once, one bad persona doesn't fail the job), then the single
whole-job grounding call, then deterministic aggregation. Runs as a detached
asyncio task started right after POST /api/analysis responds — this is the
"actual persona calls happen after the response is sent" behavior from the
design doc.
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone

from app.code_store import get_code_store
from app.config import get_settings
from app.errors import user_facing_error
from app.job_store import JobStore
from app.models import (
    AnalysisComplete,
    AnalysisRequest,
    Competitor,
    CompetitorDiagnosis,
    PersonaEvent,
    PersonaIn,
    PersonaResult,
    ReportSummary,
)
from app import reports
from app.services import publications
from app.services import aggregation
from app.services.actions import apply_generated, build_actions, diagnosis_gaps, generation_input
from app.services.grounding import empty_sources, run_grounding
from app.services.anthropic_client import job_id_var
from app.services.insights_gen import generate_insights
from app.services.pipeline import run_persona
from app.services.scoring import BrandContext, without_names

logger = logging.getLogger("hearsay.runner")


async def _run_one_persona(
    *,
    semaphore: asyncio.Semaphore,
    job_store: JobStore,
    job_id: str,
    persona: PersonaIn,
    prompts: list[str],
    brand: str,
    brand_match_names: list[str],
    competitors: list[Competitor],
    buyer_context: str | None,
    market: str | None,
    api_key: str,
    context: BrandContext | None = None,
) -> tuple[str, PersonaResult | None]:
    job_store.set_persona_status(job_id, persona.id, "running")
    async with semaphore:
        try:
            result = await run_persona(
                persona=persona,
                prompts=prompts,
                brand=brand,
                brand_match_names=brand_match_names,
                competitors=competitors,
                buyer_context=buyer_context,
                market=market,
                api_key=api_key,
                context=context,
            )
            job_store.update_persona(job_id, PersonaEvent(persona_id=persona.id, status="done", result=result))
            return persona.id, result
        except Exception as exc:  # noqa: BLE001 - one persona's failure must not sink the job
            logger.exception("persona %s failed", persona.id)
            job_store.update_persona(
                job_id, PersonaEvent(persona_id=persona.id, status="error", error=user_facing_error(exc))
            )
            return persona.id, None


async def _fail(job_store: JobStore, job_id: str, message: str) -> None:
    """Every failure path delivers nothing, so the access-code use is handed back."""
    job_store.fail(job_id, message)
    try:
        await get_code_store().refund(job_id)
    except Exception:  # noqa: BLE001 - a refund problem must not mask the job's own failure
        logger.exception("refund failed for job %s", job_id)


async def _stop(task: asyncio.Task) -> None:
    """Cancels and waits, so the task's in-flight calls are released and an
    exception it already raised is retrieved rather than logged as lost."""
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def _research_publications(request: AnalysisRequest, api_key: str, brand_names: list[str]) -> list | None:
    settings = get_settings()
    if not settings.publications_enabled:
        return []
    return await publications.research(
        # Standard tier: it decides which titles a client is told to buy, a
        # judgement like detect's research, and runs once per job (~$0.05-0.10).
        api_key=api_key, model=settings.anthropic_model,
        # Fast tier: it only lists what the research already found.
        format_model=settings.anthropic_fast_model,
        industry=request.industry, market=request.market, personas=request.personas,
        brand=request.brand, competitors=request.competitors,
        brand_names=[*brand_names, *request.brand_context_names],
    )


async def _publications_result(task: asyncio.Task, job_id: str, deadline: float) -> list | None:
    """The researched titles, or None when the research failed or ran out of
    time: enrichment, so the job completes without it (invariant 6)."""
    try:
        return await asyncio.wait_for(task, timeout=deadline)
    except TimeoutError:
        logger.error("job %s: publications passed their deadline, completing without them", job_id)
    except Exception:
        logger.exception("job %s: publications failed, completing without them", job_id)
    return None


async def _save_report(job_store: JobStore, job_id: str, request: AnalysisRequest, complete: AnalysisComplete) -> None:
    """Keeps the finished run under its access code (app.reports), so it can be
    reopened after the in-memory job expires, even once the code has no runs
    left. Fails open: the client already has the result."""
    job = job_store.get(job_id)
    if job is None:
        return
    try:
        created_at = datetime.now(timezone.utc).isoformat()
        report = reports.build(job, request, created_at)
        summary = ReportSummary(
            job_id=job_id, created_at=created_at, brand=request.brand, industry=request.industry,
            market=request.market, personas=len(report.persona_results),
            visibility_score=complete.overview.visibility_score,
        )
        if not await get_code_store().save_report(summary, reports.pack(report)):
            logger.warning("job %s: no redemption to save its report under", job_id)
    except Exception:  # noqa: BLE001
        logger.exception("could not save the report for job %s", job_id)


async def run_job(job_id: str, request: AnalysisRequest, job_store: JobStore, anthropic_api_key: str) -> None:
    settings = get_settings()
    # Child tasks (personas, grounding) copy this, so their model-call log lines carry the job.
    job_id_var.set(job_id)
    started = time.monotonic()
    semaphore = asyncio.Semaphore(settings.persona_concurrency)
    # Falls back to the bare brand name for callers that don't send aliases yet.
    brand_match_names = request.brand_match_names or [request.brand]
    context = BrandContext.of(request.brand_context_names, request.category_terms)
    # The buyer context reaches the answer call, which must never see the
    # brand (invariant 4). Confirmed live: detect wrote "Families, couples,
    # and Disney fans choosing a cruise vacation" for Disney Cruise Line.
    answer_context = request.buyer_context and without_names(
        request.buyer_context, request.brand, request.competitors,
        [request.brand, *brand_match_names, *request.brand_context_names],
    )
    if answer_context != request.buyer_context:
        logger.warning("job %s: removed brand/competitor names from the buyer context", job_id)
    publications_task: asyncio.Task | None = None

    try:
        tasks = [
            _run_one_persona(
                semaphore=semaphore,
                job_store=job_store,
                job_id=job_id,
                persona=persona,
                prompts=request.prompts.get(persona.id) or [],
                brand=request.brand,
                brand_match_names=brand_match_names,
                competitors=request.competitors,
                buyer_context=answer_context,
                market=request.market,
                api_key=anthropic_api_key,
                context=context,
            )
            for persona in request.personas
            if request.prompts.get(persona.id)
        ]

        if not tasks:
            await _fail(job_store, job_id, "No personas had prompts to analyze")
            return

        # Grounding needs only the prompts, not the persona answers, so it runs
        # alongside them instead of adding its whole duration (search, filter,
        # classification, page fetches) after them.
        grounding = asyncio.create_task(
            run_grounding(
                api_key=anthropic_api_key,
                brand=request.brand,
                industry=request.industry,
                competitors=request.competitors,
                brand_match_names=brand_match_names,
                brand_context_names=request.brand_context_names,
                category_terms=request.category_terms,
                personas=request.personas,
                prompts=request.prompts,
                market=request.market,
            )
        )
        # Needs only the category, market and personas, so it runs alongside
        # everything else and is awaited only for Actions.
        publications_task = asyncio.create_task(_research_publications(request, anthropic_api_key, brand_match_names))
        try:
            pairs = await asyncio.gather(*tasks)
        except BaseException:
            await _stop(grounding)
            raise
        results = {pid: result for pid, result in pairs if result is not None}
        personas_done = time.monotonic()
        logger.info("job %s: personas finished in %.1fs (%d of %d delivered)",
                    job_id, personas_done - started, len(results), len(tasks))

        if not results:
            await _stop(grounding)  # nothing to attach sources to; stop spending on it
            await _fail(job_store, job_id, "All persona calls failed — see per-persona errors for details")
            return

        # Sources are enrichment: a bug or bad model output anywhere in
        # grounding must not throw away persona results the client already
        # has (and refund a job that did all its spending). Invariant 6.
        try:
            sources, sitelist = await asyncio.wait_for(grounding, timeout=settings.grounding_deadline_seconds)
        except TimeoutError:
            logger.error("job %s: grounding passed its deadline, completing without sources", job_id)
            sources, sitelist = empty_sources("Source research took too long this run, so no sources are shown.")
        except Exception:
            logger.exception("job %s: grounding failed, completing without sources", job_id)
            sources, sitelist = empty_sources("Sources couldn't be researched this run, so none are shown.")

        grounding_done = time.monotonic()
        logger.info("job %s: sources finished %.1fs after the personas", job_id, grounding_done - personas_done)

        products = aggregation.build_products(results, request.brand, request.competitors)
        score_breakdown = aggregation.build_score_breakdown(
            results, products, request.brand, sources, personas=request.personas
        )
        headline = aggregation.headline_breakdown(
            score_breakdown, has_sources=bool(aggregation.measured_sources(sources))
        )

        overview = aggregation.build_overview(results, headline.score)
        overview.failed_count = len(tasks) - len(results)
        overview.top_competitor = aggregation.top_competitor(products, request.brand)

        # Deterministic, but enrichment all the same: a bug in it must not
        # throw away a delivered job (invariant 6).
        publications = await _publications_result(publications_task, job_id, settings.publications_deadline_seconds)
        try:
            actions = build_actions(
                results=results, personas=request.personas, brand=request.brand, competitors=request.competitors,
                sources=sources, sitelist=sitelist, market=request.market, publications=publications,
            )
        except Exception:
            logger.exception("job %s: actions failed, completing without them", job_id)
            actions = None

        insights_started = time.monotonic()
        insights_note = None
        try:
            competitor_diagnosis, radar, wording = await asyncio.wait_for(
                generate_insights(
                    api_key=anthropic_api_key,
                    brand=request.brand,
                    industry=request.industry,
                    buyer_context=request.buyer_context,
                    brand_summary=request.brand_summary,
                    market=request.market,
                    competitors=request.competitors,
                    personas=request.personas,
                    results=results,
                    products=products,
                    sources=sources,
                    actions=generation_input(actions, results, request.personas) if actions else None,
                ),
                timeout=settings.insights_deadline_seconds,
            )
        except TimeoutError:
            logger.error("job %s: insights passed its %.0fs deadline, completing without them",
                         job_id, settings.insights_deadline_seconds)
            competitor_diagnosis, radar, wording = CompetitorDiagnosis(rival_wins=[], brand_wins=[], gaps=[]), [], None
            insights_note = "The recommendations took too long this run, so they're left out. Your scores and answers are complete."
        if insights_note is None and not (
            wording or radar or competitor_diagnosis.rival_wins or competitor_diagnosis.brand_wins
            or competitor_diagnosis.gaps
        ):
            insights_note = "The recommendations couldn't be generated this run. Your scores and answers are complete."
        if actions is not None:
            # Each generated piece is kept only if it passes its checks; the
            # rest keep their plain fallback. Fails open like the brief itself.
            try:
                actions = apply_generated(
                    actions, wording, results=results, brand=request.brand, competitors=request.competitors,
                    brand_match_names=brand_match_names, context=context,
                )
            except Exception:
                logger.exception("job %s: checking the Actions wording failed, keeping the fallback", job_id)
            # One list of gaps: the Competitors tab shows the Actions gaps.
            competitor_diagnosis = competitor_diagnosis.model_copy(update={"gaps": diagnosis_gaps(actions)})
        logger.info("job %s: insights %s in %.1fs; job total %.1fs", job_id,
                    "left out" if insights_note else "finished", time.monotonic() - insights_started,
                    time.monotonic() - started)

        complete = AnalysisComplete(
            overview=overview,
            products=products,
            sources=sources,
            sitelist=sitelist,
            score_breakdown=score_breakdown,
            competitor_diagnosis=competitor_diagnosis,
            radar=radar,
            headline=headline,
            actions=actions,
            insights_note=insights_note,
        )
        job_store.complete(job_id, complete)
        try:
            await get_code_store().finish(job_id)
        except Exception:  # noqa: BLE001 - the client already has the result
            logger.exception("could not mark job %s finished", job_id)
        await _save_report(job_store, job_id, request, complete)
    except Exception as exc:  # noqa: BLE001 - last-resort guard so the SSE stream always terminates
        logger.exception("job %s failed", job_id)
        await _fail(job_store, job_id, user_facing_error(exc))
    finally:
        # Never left running past its job (failed, cancelled or done early).
        if publications_task is not None and not publications_task.done():
            await _stop(publications_task)

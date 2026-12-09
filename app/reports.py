"""A finished job as a saved report: everything the report screen shows,
plus every answer's text, compressed for the reports table in codes.db.

Reports are saved under the access code that paid for the run, so a code
with no runs left can still open them. Not a general job store: only
finished jobs are saved, and in-progress streams still live in memory.
"""
from __future__ import annotations

import zlib

from app.models import AnalysisRequest, AnswerOut, PersonaAnswers, PersonaResult, PromptAnswers, StoredReport


def persona_answers(persona_id: str, result: PersonaResult) -> PersonaAnswers:
    """Every answer to one persona's prompts, in each exchange's sample order.
    One definition for the live /answers endpoint and the saved report."""
    return PersonaAnswers(
        persona_id=persona_id,
        prompts=[
            PromptAnswers(
                prompt=ex.prompt,
                answers=[AnswerOut(mentioned=a.mentioned, sentiment=a.sentiment, rank=a.rank, names=a.names,
                                   parts=a.parts) for a in ex.samples],
            )
            for ex in result.exchanges
        ],
    )


def build(job, request: AnalysisRequest, created_at: str) -> StoredReport:
    results = {pid: ev.result for pid, ev in job.personas.items() if ev.result is not None}
    return StoredReport(
        job_id=job.job_id, created_at=created_at, brand=request.brand, industry=request.industry,
        market=request.market, competitors=request.competitors, personas=request.personas,
        persona_results=results, result=job.result,
        answers={pid: persona_answers(pid, r) for pid, r in results.items()},
    )


def pack(report: StoredReport) -> bytes:
    return zlib.compress(report.model_dump_json(by_alias=True).encode("utf-8"), 6)


def unpack(body: bytes) -> StoredReport:
    return StoredReport.model_validate_json(zlib.decompress(body))

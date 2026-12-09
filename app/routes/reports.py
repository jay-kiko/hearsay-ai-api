"""Saved reports, listed and opened by the access code that paid for them.

Usable with a code that has no runs left: viewing spends nothing. A revoked
code sees nothing. The code is sent in the body, never in a URL, so it stays
out of access logs.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app import reports
from app.code_store import get_code_store
from app.models import OpenReportRequest, ReportsRequest, ReportSummary, StoredReport
from app.rate_limit import ensure_not_throttled
from app.routes._access import raise_for_status

router = APIRouter()


async def _require_viewable_code(code: str, request: Request) -> None:
    ensure_not_throttled(request)
    status = await get_code_store().status(code)
    raise_for_status("ok" if status in ("valid", "exhausted") else status, request)


@router.post("/api/reports", response_model=list[ReportSummary])
async def list_reports(body: ReportsRequest, request: Request) -> list[ReportSummary]:
    await _require_viewable_code(body.access_code, request)
    return await get_code_store().list_reports(body.access_code)


@router.post("/api/reports/open", response_model=StoredReport)
async def open_report(body: OpenReportRequest, request: Request) -> StoredReport:
    await _require_viewable_code(body.access_code, request)
    stored = await get_code_store().report_body(body.job_id, body.access_code)
    if stored is None:
        # Same answer for "no such report" and "another code's report".
        raise HTTPException(status_code=404, detail="Report not found")
    return reports.unpack(stored)

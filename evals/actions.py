"""Live eval for the Actions brief: a whole job per gold case (personas ->
prompts -> answers + sources -> Actions -> insights), through runner.run_job
itself, so the wiring is what gets tested. Writes each case's Actions brief
and the model's raw wording, then screens them.

Costs real API calls (every answer call, unlike evals/run.py) and needs
ANTHROPIC_API_KEY. Get a cost estimate and an OK before running it.

    python -m evals.actions run out/actions.json
    python -m evals.actions report out/actions.json

The report screens; it can't tell you a statement reads well or a credited
phrase is what the answer praised. Read every gap.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from collections import Counter

from app import runner
from app.job_store import JobStore
from app.models import AnalysisRequest, Competitor, PersonaIn
from app.services.persona_gen import generate_personas
from app.services.prompt_gen import generate_prompts
from evals.cases import CASES
from evals.metrics import STOCK

PERSONAS, PROMPTS = 4, 3


class _NoCodes:
    async def refund(self, job_id):
        pass

    async def finish(self, job_id):
        pass


async def _run_case(api_key: str, c: dict, raw: dict) -> dict:
    comps = [Competitor(name=n, match_names=m) for n, m in c["comps"]]
    personas = await generate_personas(
        api_key=api_key, industry=c["industry"], competitors=comps, buyer_context=c["buyer"],
        brand_summary=c["summary"], market=c["market"], persona_count=PERSONAS,
    )
    persona_in = [PersonaIn(id=p.id, title=p.title, role=p.role, pains=p.pains, criteria=p.criteria, desc=p.desc)
                  for p in personas]
    prompts = await generate_prompts(
        api_key=api_key, brand=c["brand"], industry=c["industry"], buyer_context=c["buyer"],
        brand_summary=c["summary"], market=c["market"], personas=persona_in, prompts_per_persona=PROMPTS,
    )
    request = AnalysisRequest(
        brand=c["brand"], brand_match_names=c["aliases"], brand_context_names=c.get("context_names") or [],
        category_terms=c.get("category_terms") or [], industry=c["industry"], competitors=comps,
        buyer_context=c["buyer"], brand_summary=c["summary"], market=c["market"],
        personas=persona_in, prompts=prompts, access_code="EVAL-EVAL",
    )
    jobs = JobStore(ttl_seconds=3600)
    job = jobs.create_job([p.id for p in persona_in])
    await runner.run_job(job.job_id, request, jobs, api_key)
    done = jobs.get(job.job_id)
    if done.result is None:
        return dict(case=c["name"], error=done.error or "no result")
    return dict(
        case=c["name"],
        personas={p.id: p.title for p in persona_in},
        actions=done.result.actions.model_dump(by_alias=True) if done.result.actions else None,
        rawWording=raw.get(c["brand"]),
        insightsNote=done.result.insights_note,
        visibility=done.result.overview.visibility_score,
    )


async def run(out_path: str) -> None:
    api_key = os.environ["ANTHROPIC_API_KEY"]
    raw: dict[str, dict | None] = {}
    real = runner.generate_insights

    async def recording(**kw):
        diagnosis, radar, wording = await real(**kw)
        raw[kw["brand"]] = wording
        return diagnosis, radar, wording

    runner.generate_insights = recording
    runner.get_code_store = lambda: _NoCodes()
    results = await asyncio.gather(*(_run_case(api_key, c, raw) for c in CASES), return_exceptions=True)
    out = [r if isinstance(r, dict) else dict(case=c["name"], error=repr(r)) for c, r in zip(CASES, results)]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(out_path, "->", [o.get("error", "ok") for o in out])


def _words(text: str) -> int:
    return len((text or "").split())


def report(path: str) -> None:
    names = {c["name"]: c["names"] for c in CASES}
    for case in json.load(open(path)):
        if "error" in case:
            print(f"[{case['case']}] ERROR {case['error'][:160]}")
            continue
        brief, raw = case["actions"], case.get("rawWording") or {}
        if not brief:
            print(f"[{case['case']}] no Actions brief ({case.get('insightsNote')})")
            continue
        gaps = brief["gaps"]
        raw_gaps = {g.get("id"): g for g in raw.get("gaps") or [] if isinstance(g, dict)}
        statements = [g["statement"] for g in gaps]
        openers = Counter(" ".join(s.lower().split()[:2]) for s in statements)
        offered = sum(len(g.get("credited") or []) for g in raw_gaps.values())
        kept = sum(len(g["credited"]) for g in gaps)
        topics = [t for p in brief["topics"] for t in p["topics"]]
        offered_topics = sum(len(p.get("topics") or []) for p in raw.get("topics") or [] if isinstance(p, dict))
        leaks = [t for t in [*(g["label"] for g in gaps), *topics] if any(n in t.lower() for n in names[case["case"]])]
        print(
            f"[{case['case']}] visibility={brief['score']} -> {brief['projectedLow']}-{brief['projectedHigh']} | "
            f"gaps={len(gaps)} generated={sum(g['generated'] for g in gaps)}/{len(gaps)} | "
            f"statement words max={max(map(_words, statements), default=0)} | "
            f"repeated openers={sum(n for n in openers.values() if n > 1)} | "
            f"credited kept={kept}/{offered} | verdict generated={brief['verdictGenerated']} | "
            f"page topics kept={sum(bool(g.get('pageTopic')) for g in gaps)}/{len(gaps)} | "
            f"topics kept={len(topics)}/{offered_topics} | "
            f"stock={sum(any(s in t.lower() for s in STOCK) for t in [*statements, brief['verdict'], *topics])} | "
            f"name leaks in labels/topics={leaks}"
        )
        media = brief["media"]
        print(f"    media: available={media['available']} sites={[s['domain'] for s in media['sites']]} "
              f"programmatic={[s['domain'] for s in media['programmatic']]} "
              f"not programmatic={media['notProgrammatic']} unchecked={media['unchecked']}")
        pubs = media.get("publications") or []
        pub_leaks = [x["name"] for x in pubs if any(n in (x["name"] + " " + x["why"]).lower() for n in names[case["case"]])]
        print(f"    publications: {len(pubs)} | note={media.get('publicationsNote')!r} | "
              f"with formats={sum(bool(x['formats']) for x in pubs)} | found by questions={sum(x['questions'] > 0 for x in pubs)} | "
              f"named in answers={sum(x['namedInAnswers'] > 0 for x in pubs)} | name leaks={pub_leaks}")
        for x in pubs:
            print(f"       {x['name']} ({x['domain']}) {x['kind']} · {x['language']} · {x['market']} | "
                  f"personas={x['personaIds']} found={x['foundByPersonaIds']} | formats={x['formats']} | {x['why']}")
        print(f"    verdict: {brief['verdict']}")
        for g in gaps:
            print(f"    {g['id']} [{g.get('kind', 'named_instead')}] {g['persona']} | "
                  f"negative {g.get('negativeAnswers', 0)}/{g['answers']} | "
                  f"leader {g['leader'] or '-'} {g['leaderAnswers']}/{g['answers']}, "
                  f"you {g['brandAnswers']} | worth +{g['worthLow']}..+{g['worthHigh']} | "
                  f"targets={[t['domain'] for t in g['targets']]} | evidence={'yes' if g['evidence'] else 'no'}")
            print(f"       label: {g['label']}   statement: {g['statement']}")
            print(f"       credited: {g['credited']}")
            print(f"       page topic: {g.get('pageTopic')!r}  covers: {[q['prompt'] for q in g.get('questions') or []]}")
            r = raw_gaps.get(g["id"]) or {}
            if not g["generated"] and r:
                print(f"       REJECTED statement: {r.get('statement')!r} label: {r.get('label')!r}")
            dropped = [p for p in r.get("credited") or [] if p.lower() not in (k.lower() for k in g["credited"])]
            if dropped:
                print(f"       dropped phrases: {dropped}")
            if r.get("pageTopic") and not g.get("pageTopic"):
                print(f"       REJECTED page topic: {r['pageTopic']!r}")
        if raw.get("verdict") and not brief["verdictGenerated"]:
            print(f"    REJECTED verdict: {raw['verdict']!r}")
        for p in brief["topics"]:
            print(f"    topics {case['personas'].get(p['personaId'], p['personaId'])}: {p['topics']}")


if __name__ == "__main__":
    command, path = sys.argv[1], sys.argv[2]
    asyncio.run(run(path)) if command == "run" else report(path)

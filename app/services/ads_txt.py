"""Whether a site sells its ads programmatically, measured from its ads.txt.

ads.txt (IAB Tech Lab) is the public file at a site's root listing every ad
system authorised to sell its inventory, one record per line:
``google.com, pub-123, DIRECT, f08c47fec0942fa0``. Buyers' DSPs check it to
avoid spoofed inventory, so ad-supported sites keep it current. A site that
lists sellers is buyable through those exchanges; it doesn't say the buyer's
DSP reaches it in a given market or at what price, so rates come only from
the DSP inventory export (inventory.py).

Measured, never inferred (invariant 2): a model can't know which niche blogs
run ads, and the search's sites rarely appear in the DSP export.
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Literal

from app.services import source_quality as sq

logger = logging.getLogger(__name__)

# Big publishers' files run past a megabyte (one line per reseller); the first
# few hundred KB hold plenty of records to say who sells the site.
_MAX_BYTES = 300_000
_RELATIONSHIPS = {"DIRECT", "RESELLER"}
_DOMAIN = re.compile(r"^[a-z0-9-]+(\.[a-z0-9-]+)+$")

# Ad-system domains as buyers know them. Unlisted systems still count, shown
# by domain.
SELLER_NAMES = {
    "google.com": "Google",
    "rubiconproject.com": "Magnite",
    "magnite.com": "Magnite",
    "spotx.tv": "Magnite",
    "spotxchange.com": "Magnite",
    "pubmatic.com": "PubMatic",
    "indexexchange.com": "Index Exchange",
    "openx.com": "OpenX",
    "appnexus.com": "Microsoft (Xandr)",
    "xandr.com": "Microsoft (Xandr)",
    "triplelift.com": "TripleLift",
    "sharethrough.com": "Sharethrough",
    "criteo.com": "Criteo",
    "amazon-adsystem.com": "Amazon",
    "aps.amazon.com": "Amazon",
    "yahoo.com": "Yahoo",
    "sovrn.com": "Sovrn",
    "lijit.com": "Sovrn",
    "33across.com": "33Across",
    "smartadserver.com": "Equativ",
    "equativ.com": "Equativ",
    "freewheel.tv": "FreeWheel",
    "teads.tv": "Teads",
    "media.net": "Media.net",
    "mediavine.com": "Mediavine",
    "raptive.com": "Raptive",
    "adthrive.com": "Raptive",
    "ezoic.com": "Ezoic",
    "taboola.com": "Taboola",
    "outbrain.com": "Outbrain",
    "inmobi.com": "InMobi",
    "unrulymedia.com": "Unruly",
    "gumgum.com": "GumGum",
    "verve.com": "Verve",
    "smaato.com": "Smaato",
    "adform.com": "Adform",
}


@dataclass
class AdsTxt:
    # sells: lists at least one seller; none: no file, or a page that isn't
    # one; unknown: couldn't read it (blocked, timed out), so not "none".
    status: Literal["sells", "none", "unknown"]
    # Distinct sellers, known names first in file order, then other domains.
    sellers: list[str] = field(default_factory=list)


def parse(text: str) -> list[str]:
    """Seller names from ads.txt text. Skips comments, variables
    (``contact=``, ``OWNERDOMAIN=``) and malformed lines, so an HTML page
    served at /ads.txt yields nothing."""
    known: list[str] = []
    other: list[str] = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or ("=" in line and "," not in line.split("=", 1)[0]):
            continue
        fields_ = [f.strip() for f in line.split(",")]
        if len(fields_) < 3 or fields_[2].upper() not in _RELATIONSHIPS:
            continue
        system = fields_[0].lower().removeprefix("www.")
        if not _DOMAIN.match(system):
            continue
        name = SELLER_NAMES.get(system)
        bucket, value = (known, name) if name else (other, system)
        if value not in known and value not in other:
            bucket.append(value)
    return known + other


def _judge(status: int, content_type: str, text: str) -> AdsTxt:
    if status in (404, 410):
        return AdsTxt("none")
    if not 200 <= status < 300:
        return AdsTxt("unknown")  # 401/403/429/5xx: blocked or down, not absent
    if "html" in content_type.lower():
        return AdsTxt("none")  # a site that answers every path with a page
    sellers = parse(text)
    return AdsTxt("sells", sellers) if sellers else AdsTxt("none")


async def check(domains: list[str], *, timeout: float = 5.0, deadline: float = 10.0,
                concurrency: int = 8) -> dict[str, AdsTxt]:
    """https://<domain>/ads.txt for each domain, through the same
    public-address checks as page reads. Never raises: a failure is unknown."""
    results: dict[str, AdsTxt] = {}
    semaphore = asyncio.Semaphore(concurrency)
    async with sq.public_only_client(timeout=timeout) as client:

        async def one(domain: str) -> None:
            url = f"https://{domain}/ads.txt"
            if not sq.is_public_http_url(url):
                results[domain] = AdsTxt("unknown")
                return

            async def fetch() -> AdsTxt:
                async with client.stream("GET", url) as response:
                    raw = bytearray()
                    if 200 <= response.status_code < 300:
                        async for chunk in response.aiter_bytes():
                            raw.extend(chunk)
                            if len(raw) >= _MAX_BYTES:
                                break
                    # Cut at the last whole line: a record split mid-way would misparse.
                    body = bytes(raw[: raw.rfind(b"\n") + 1] if len(raw) >= _MAX_BYTES else raw)
                    return _judge(response.status_code, response.headers.get("content-type", ""),
                                  body.decode(response.encoding or "utf-8", errors="replace"))

            async with semaphore:
                try:
                    results[domain] = await asyncio.wait_for(fetch(), timeout=deadline)
                except Exception as exc:  # noqa: BLE001 - blocked address, timeout, refused: unknown
                    # The site came back from a search, so a failed connection
                    # says nothing about whether it sells ads.
                    logger.info("ads.txt unreadable for %s: %r", domain, exc)
                    results[domain] = AdsTxt("unknown")

        await asyncio.gather(*(one(d) for d in set(domains)))
    return results

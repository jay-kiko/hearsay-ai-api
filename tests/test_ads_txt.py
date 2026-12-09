"""ads.txt: parsed strictly (a page served at /ads.txt is not one) and read
through the same public-address checks as source pages."""
import httpx
import pytest

from app.services import ads_txt
from app.services import source_quality as sq

SAMPLE = """# ads.txt for example.com
contact=ads@example.com
OWNERDOMAIN=example.com
google.com, pub-1234567890, DIRECT, f08c47fec0942fa0
Google.com, pub-999, RESELLER
www.rubiconproject.com, 12345, RESELLER, 0bfd66d529a55807 # Magnite
pubmatic.com, 156000, RESELLER, 5d62403b186f2ace
smallssp.io, abc, DIRECT
broken line without fields
notanssp, 1, DIRECT
other.example, 1, PARTNER
"""


def test_parse_lists_sellers_by_name_known_first_and_skips_variables_and_junk():
    assert ads_txt.parse(SAMPLE) == ["Google", "Magnite", "PubMatic", "smallssp.io"]


def test_an_html_page_or_empty_file_is_not_an_ads_txt():
    assert ads_txt.parse("<!doctype html><html><body>Not found</body></html>") == []
    assert ads_txt._judge(200, "text/html; charset=utf-8", SAMPLE).status == "none"
    assert ads_txt._judge(200, "text/plain", "# nothing here\n").status == "none"


@pytest.mark.parametrize("status,expected", [(404, "none"), (410, "none"), (403, "unknown"), (429, "unknown"),
                                             (503, "unknown")])
def test_missing_is_none_but_blocked_is_unknown(status, expected):
    assert ads_txt._judge(status, "text/plain", SAMPLE).status == expected


def _client_for(handler):
    """public_only_client with a fake transport, keeping its address guard."""
    real = sq.public_only_client

    def make(*, timeout):
        client = real(timeout=timeout)
        client._transport = httpx.MockTransport(handler)
        return client
    return make


async def test_check_reads_each_sites_root_ads_txt(monkeypatch):
    seen = []

    def handler(request):
        seen.append(str(request.url))
        if request.url.host == "sells.example":
            return httpx.Response(200, text=SAMPLE, headers={"content-type": "text/plain"})
        if request.url.host == "missing.example":
            return httpx.Response(404)
        return httpx.Response(403)

    async def public(host):
        return True

    monkeypatch.setattr(sq, "resolves_public", public)
    monkeypatch.setattr(sq, "public_only_client", _client_for(handler))
    result = await ads_txt.check(["sells.example", "missing.example", "blocked.example"])
    assert sorted(seen) == [f"https://{d}/ads.txt" for d in ("blocked.example", "missing.example", "sells.example")]
    assert result["sells.example"].status == "sells" and result["sells.example"].sellers[0] == "Google"
    assert result["missing.example"].status == "none"
    assert result["blocked.example"].status == "unknown"


async def test_check_never_fetches_an_internal_address(monkeypatch):
    fetched = []

    def handler(request):
        fetched.append(str(request.url))
        return httpx.Response(200, text=SAMPLE)

    async def private(host):
        return False  # e.g. a name that resolves to 169.254.169.254

    monkeypatch.setattr(sq, "resolves_public", private)
    monkeypatch.setattr(sq, "public_only_client", _client_for(handler))
    result = await ads_txt.check(["rebind.example", "localhost"])
    assert fetched == [] and {r.status for r in result.values()} == {"unknown"}

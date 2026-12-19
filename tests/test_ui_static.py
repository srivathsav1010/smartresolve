"""The web interface is plain static files served by the API. These checks make sure
the pages, scripts and fonts are reachable and are not cached stale."""
import re
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "app" / "static" / "assets"


def test_index_served_without_cache(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert r.headers["cache-control"] == "no-cache"
    assert 'id="app"' in r.text


def test_index_has_no_demo_credentials(client):
    text = client.get("/").text
    for secret in ("Admin@12345", "Agent@12345", "Customer@12345"):
        assert secret not in text


def test_every_file_the_page_links_to_is_served(client):
    html = client.get("/").text
    urls = re.findall(r'(?:href|src)="(/assets/[^"?]+)', html)
    assert urls, "index.html should link to /assets files"
    for url in urls:
        r = client.get(url)
        assert r.status_code == 200, url
        assert r.headers["cache-control"] == "no-cache"


def test_all_scripts_and_fonts_are_served(client):
    for f in ASSETS.rglob("*"):
        if f.is_file() and f.suffix in {".js", ".css", ".woff2"}:
            rel = f.relative_to(ASSETS).as_posix()
            assert client.get("/assets/" + rel).status_code == 200, rel


def test_every_js_import_resolves():
    # relative imports between modules must point at files that exist
    for f in (ASSETS / "js").rglob("*.js"):
        for target in re.findall(r'from\s+"(\.{1,2}/[^"]+)"', f.read_text(encoding="utf-8")):
            assert (f.parent / target).resolve().is_file(), f"{f.name} imports missing {target}"


def test_no_inner_html_or_remote_urls_in_scripts():
    # the interface builds the page with textContent only, and loads nothing from other sites
    for f in (ASSETS / "js").rglob("*.js"):
        src = "\n".join(l for l in f.read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith("//"))
        assert "innerHTML" not in src, f.name
        assert "insertAdjacentHTML" not in src, f.name
        assert not re.search(r'https?://(?!www\.w3\.org)', src), f.name
    css = (ASSETS / "app.css").read_text(encoding="utf-8")
    assert not re.search(r'https?://(?!www\.w3\.org)', css)
    assert "@import" not in css


def test_unknown_asset_is_404(client):
    assert client.get("/assets/nope.js").status_code == 404

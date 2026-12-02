import pathlib
import unicodedata

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

STATIC = pathlib.Path(__file__).resolve().parents[1] / "app" / "static"


def test_no_emoji_or_decorative_symbols_in_the_ui():
    bad = []
    for name in ("index.html", "app.js", "style.css"):
        for ch in (STATIC / name).read_text(encoding="utf-8"):
            if (unicodedata.category(ch) == "So" and not "\u2500" <= ch <= "\u257f") or ch == "\ufe0f":   # box-drawing is only in code comments
                bad.append((name, ch, hex(ord(ch))))
    assert not bad, bad[:10]


def test_ui_assets_revalidate_and_the_font_is_bundled(tmp_path):
    app = create_app(Settings(data_dir=str(tmp_path)), start_queue=False)
    with TestClient(app) as c:
        for path in ("/", "/app.js", "/style.css", "/vendor/porto-buena.otf",
                     "/vendor/vault-logo.png", "/vendor/vault-icon.png"):
            r = c.get(path)
            assert r.status_code == 200, path
            assert "no-cache" in r.headers.get("cache-control", ""), path
    assert "vendor/porto-buena.otf" in (STATIC / "style.css").read_text(encoding="utf-8")
    index = (STATIC / "index.html").read_text(encoding="utf-8")
    assert 'app.js?v=' in index
    assert 'vendor/vault-logo.png' in index and 'vendor/vault-icon.png' in index

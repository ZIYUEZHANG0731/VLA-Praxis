"""Keep relative links usable from a plain checkout and from a Pages project path."""
from html.parser import HTMLParser
from pathlib import Path
import re
import sys
import unittest
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs"
sys.path.insert(0, str(ROOT / "tools"))
from preview import asset, byte_span


class LocalPage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.anchors = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key == "id":
                self.anchors.append(value)
            if key in ("href", "src", "poster"):
                self.links.append(value)


class DocumentationTests(unittest.TestCase):
    def test_preview_paths(self):
        self.assertEqual(asset("/?lang=zh"), SITE / "index.html")
        self.assertEqual(asset("/VLA-Praxis/"), SITE / "index.html")
        clip = "assets/clips/case-05-02.mp4"
        self.assertEqual(asset("/VLA-Praxis/" + clip), SITE / clip)
        for path in ("/README.md", "/assets/", "/assets/%2e%2e/../tools/preview.py",
                     "/.git/config", "/unlisted.zip"):
            self.assertIsNone(asset(path), path)

    def test_video_ranges(self):
        for header, result in (("bytes=3-6", (3, 7)), ("bytes=5-", (5, 10)),
                               ("bytes=-3", (7, 10)), ("bytes=8-12", (8, 10)),
                               ("bytes=-40", (0, 10)), ("bytes=0-0", (0, 1)),
                               (None, None), ("bytes=0-1,3-4", None)):
            self.assertEqual(byte_span(header, 10), result, header)
        for header in ("bytes=10-", "bytes=7-2", "bytes=-0"):
            with self.assertRaises(ValueError):
                byte_span(header, 10)

    def test_site_paths(self):
        page = LocalPage()
        page.feed((SITE / "index.html").read_text(encoding="utf-8"))
        self.assertEqual(len(set(page.anchors)), len(page.anchors))
        for url in page.links:
            with self.subTest(url=url):
                target = urlsplit(url)
                if target.scheme or target.netloc:
                    self.assertEqual(target.scheme, "https")
                    self.assertEqual(target.netloc, "github.com")
                    self.assertTrue(target.path == "/ZIYUEZHANG0731/VLA-Praxis" or
                                    target.path.startswith("/ZIYUEZHANG0731/VLA-Praxis/"))
                    continue
                self.assertFalse(target.path.startswith("/"))
                if target.path:
                    path = (SITE / unquote(target.path)).resolve()
                    self.assertTrue(path.is_relative_to(SITE) and path.is_file())
                if target.fragment:
                    self.assertIn(target.fragment, page.anchors)
        self.assertFalse(any(urlsplit(u).path.endswith(".zip") for u in page.links))
        for url in re.findall(r"url\(([^)]+)\)", (SITE / "assets/site.css").read_text(encoding="utf-8")):
            self.assertTrue((SITE / "assets" / url).is_file(), url)

    def test_markdown_links(self):
        for file in ROOT.rglob("*.md"):
            if ".git" in file.parts:
                continue
            for url in re.findall(r"\]\(([^)\s]+)\)", file.read_text(encoding="utf-8")):
                target = urlsplit(url)
                if target.scheme or not target.path:
                    continue
                with self.subTest(document=file.name, url=url):
                    path = (file.parent / unquote(target.path)).resolve()
                    self.assertTrue(path.is_relative_to(ROOT) and path.exists())


if __name__ == "__main__":
    unittest.main()

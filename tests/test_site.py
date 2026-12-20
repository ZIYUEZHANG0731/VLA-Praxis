"""Exercise the public site's publication boundary and playable media catalog."""
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs"


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = (SITE / "index.html").read_text(encoding="utf-8")
        cls.script = (SITE / "assets/site.js").read_text(encoding="utf-8")

    def test_public_catalog(self):
        blocks = re.findall(r'<script type="application/json" id="data">(.*?)</script>', self.page, re.S)
        self.assertEqual(len(blocks), 1)
        data = json.loads(blocks[0])
        self.assertEqual(set(data), {"media"})
        clips = SITE / "assets/clips"
        self.assertEqual(len(data["media"]), 22)
        for ext in (".jpg", ".mp4"):
            self.assertEqual({f.stem for f in clips.glob("*" + ext)}, set(data["media"]))
        self.assertEqual(set(re.findall(r'case-\d\d-\d\d', self.script)), set(data["media"]))
        for key, item in data["media"].items():
            self.assertRegex(key, r"^case-\d\d-\d\d$")
            self.assertLessEqual(set(item), {"frames", "steps", "success", "size", "stride", "src_frames"})
            self.assertTrue(item["frames"] > 0 and item["steps"] > 0)
            self.assertIs(type(item["success"]), bool)
            self.assertEqual(len(item["size"]), 2)

    def test_reported_rates_match_charts(self):
        from decimal import Decimal, ROUND_HALF_UP
        meters = re.findall(r'<meter value="(\d+)" max="800"', self.page)
        self.assertEqual(len(set(meters)), 5)
        for name in ("README.md", "README_zh.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            for value in set(meters):
                pct = (Decimal(value) / 8).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                self.assertIn(f"{pct}%", text, name)
                self.assertIn(f">{value}/800<", self.page)

    def test_resources(self):
        self.assertEqual(self.page.count('data-case="'), 9)
        self.assertIn("github.com/ZIYUEZHANG0731/VLA-Praxis", self.page)
        self.assertIn("CITATION.cff", self.page)
        self.assertIn("LICENSE", self.page)
        self.assertNotRegex(self.page + self.script, r"(?i)\.zip\b|\.csv\b|\.jsonl\b|\.parquet\b")
        for path in SITE.rglob("*"):
            self.assertFalse(path.is_symlink(), str(path))
            if not path.is_file() or path.name in (".nojekyll", ".DS_Store"):
                continue
            self.assertIn(path.suffix, {".html", ".css", ".js", ".jpg", ".mp4", ".woff2", ".txt"})
        self.assertTrue((SITE / "assets/VLA-Praxis-Showcase-1080p.mp4").stat().st_size > 0)

    def test_coverage_and_fixed_budget_are_distinguished(self):
        from decimal import Decimal, ROUND_HALF_UP
        coverage = (Decimal(13400) / 320).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        for name in ("README.md", "README_zh.md", "docs/index.html"):
            with self.subTest(document=name):
                text = (ROOT / name).read_text(encoding="utf-8")
                for value in ("0/320", "134/320", f"{coverage}%", "26.4", "8.6", "4.8"):
                    self.assertIn(value, text)
                self.assertIn("Spatial 换位" if name.endswith("_zh.md") else "Spatial Swap", text)
                self.assertIn("换位开发集" if name.endswith("_zh.md") else "development set", text)


if __name__ == "__main__":
    unittest.main()

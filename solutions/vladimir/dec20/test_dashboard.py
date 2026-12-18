"""Portable demo checks without weights, dependencies or network."""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent


@unittest.skipUnless((ROOT / "build_demo.py").exists(), "Standalone dashboard is outside the inference image")
class PortableDemo(unittest.TestCase):
    def test_synthetic_only(self):
        from build_demo import public_sample
        data = dict(symbol="DEMO", symbols=["DEMO"], bars=[[0]], length=1, step=60000,
                    thresholds=[], rank={"private": True}, feedStatus="EMPTY")
        self.assertNotIn("rank", public_sample(data))
        self.assertNotIn("feedStatus", public_sample(data))
        for change in (dict(src="record"), dict(symbol="ABC"), dict(symbols=["ABC"])):
            with self.assertRaises(ValueError):
                public_sample({**data, **change})

    def test_build(self):
        from build_demo import public_sample
        page = (ROOT / 'MarketScreener.html').read_text(encoding='utf-8-sig')
        template = (ROOT / 'dashboard.html').read_text(encoding='utf-8-sig')
        js = (ROOT / 'dashboard.js').read_text(encoding='utf-8-sig')
        opening = '<script id="sample" type="application/json">'
        self.assertIn("default-src 'none'", page)
        self.assertNotIn('<script src=', page)
        self.assertIn('<script>' + js + '</script>', page)
        self.assertIn(template.split('<style>', 1)[1].split('<script src=', 1)[0], page)
        data = json.loads(page.split(opening)[1].split('</script>')[0])
        self.assertEqual(set(data), {'1m', '5m', '15m', '1h', '4h', '1D'})
        for tf, sample in data.items():
            self.assertEqual(public_sample(sample), sample)
            self.assertEqual(sample['src'], 'demo')
            self.assertEqual(sample['symbols'], ['DEMO'])
            self.assertFalse(sample['archive'] or sample['record'])
            bars = sample['bars']
            self.assertTrue(any(row[6] for row in bars))
            for left, right in zip(bars, bars[1:]):
                self.assertEqual(right[0] - left[0], sample['step'])
            for row in bars:
                t, o, h, low, c, volume, result = row
                self.assertTrue(0 < low <= min(o, c) <= max(o, c) <= h)
                self.assertGreater(volume, 0)
                if result:
                    self.assertEqual(result[7], t + sample['step'])
                    self.assertEqual(result[5] is not None, tf == '1m')


if __name__ == '__main__':
    unittest.main()

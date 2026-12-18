import unittest
from types import SimpleNamespace
import pandas as pd
from multi_head.bilingual import FIELDS, clean, encode_fields, pack


class OptionalFields(unittest.TestCase):
    tok = SimpleNamespace(
        cls_token_id=101, sep_token_id=102, encode=lambda x, **kwargs: [int(x)]
    )

    def test_missing(self):
        for value in [None, float("nan"), pd.NA, " NAN ", "", "  ", "null", "<NA>"]:
            self.assertEqual(clean(value), "")
        self.assertEqual(clean("nanotechnology"), "nanotechnology")
        with self.assertRaises(ValueError):
            pack(encode_fields({}, self.tok), self.tok)

    def test_all_combinations(self):
        for mask in range(1, 16):
            row = {
                k: str(i + 1) if mask & 1 << i else "NaN" for i, k in enumerate(FIELDS)
            }
            tokens = pack(encode_fields(row, self.tok), self.tok)
            expected = [101]
            for i in range(4):
                if mask & 1 << i:
                    expected.extend([i + 1, 102])
            self.assertEqual(tokens, expected)

    def test_limit(self):
        parts = dict(
            title=[1] * 5, title_eng=[2] * 6, abstract=[3] * 800, abstract_eng=[4] * 50
        )
        ids = pack(parts, self.tok)
        self.assertEqual(len(ids), 512)
        self.assertEqual([ids.count(i) for i in range(1, 5)], [5, 6, 446, 50])

    def test_order(self):
        from multi_head.bilingual import ORDER

        tok = OptionalFields.tok
        row = {k: [i + 1] for i, k in enumerate(FIELDS)}
        self.assertEqual(
            pack(row, tok, order=ORDER), [101, 1, 102, 3, 102, 2, 102, 4, 102]
        )

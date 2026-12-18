"""PaperScope API tests with a tiny deterministic stand-in for the private checkpoint."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from multi_head.bilingual import LEVELS
from paper_gui.__main__ import create_app


class PaperScopeTest(unittest.TestCase):
    def setUp(self):
        tokenizer = SimpleNamespace(
            cls_token_id=101,
            sep_token_id=102,
            encode=lambda text, **kw: [1] * len(text),
        )
        labels = {
            key: {"id_to_label": {"0": "A", "1": "B", "2": "C"}} for key in LEVELS
        }
        model = torch.nn.Linear(1, 1)
        with patch("paper_gui.__main__.load", return_value=(tokenizer, model, labels)):
            self.client = create_app().test_client()

    def test_page_and_status(self):
        with self.client.get("/") as response:
            self.assertIn(b"PaperScope", response.data)
        self.assertTrue(self.client.get("/api/status").json["bilingual"])

    def test_invalid_requests(self):
        for body in (
            {},
            {"title": " nan ", "abstract": None},
            {"title": 1},
            {"abstract_eng": "x" * 10001},
            ["invalid"],
        ):
            self.assertEqual(
                self.client.post("/api/classify", json=body).status_code, 400
            )

    @patch("multi_head.bilingual.predict_batch")
    def test_partial_input(self, predict):
        predict.return_value = [torch.tensor([[0.0, 1.0, 2.0]]) for _ in LEVELS]
        response = self.client.post(
            "/api/classify",
            json={
                "title": "국문 제목",
                "title_eng": "NaN",
                "abstract": None,
                "abstract_eng": "a" * 600,
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["fields"], ["title", "abstract_eng"])
        self.assertEqual(response.json["tokens"], 512)
        self.assertTrue(response.json["truncated"])
        self.assertEqual(
            [row[0]["label"] for row in response.json["levels"]], ["C"] * 4
        )

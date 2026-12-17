"""Small tests for the local baselines. No model download or running service needed."""

import json
import runpy
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from local_llm.local_llm import call_ollama, postprocess_llm_result


class TaggingTests(unittest.TestCase):
    def test_tfidf(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "tags.csv"
            with patch.object(
                sys,
                "argv",
                [
                    "keyword_extraction",
                    "--input_data",
                    "examples/papers.csv",
                    "--top_k",
                    "3",
                    "--output_path",
                    str(output),
                ],
            ):
                runpy.run_module("local_llm.keyword_extraction", run_name="__main__")
            tags = pd.read_csv(output)
            self.assertEqual(tags.groupby("row_index").size().to_list(), [3, 3, 3])
            self.assertIn("battery", tags.loc[tags.row_index == 0, "predicted_tag"].values)

    @patch("local_llm.local_llm.requests.post")
    def test_ollama_response_and_support(self, post):
        payload = {
            "tags": [
                {
                    "evidence_span": "battery sensors",
                    "canonical_tag": "solar energy",
                    "tag_type": "Unknown",
                    "confidence": 1.5,
                }
            ]
        }
        post.return_value.json.return_value = {"response": json.dumps(payload)}
        parsed, _ = call_ollama("http://localhost:11434", "sample", "prompt", max_retries=1)
        self.assertEqual(post.call_args.args[0], "http://localhost:11434/api/generate")
        tag = postprocess_llm_result(parsed, "Battery sensors", "Voltage measurements")["tags"][0]
        self.assertTrue(tag["evidence_span_supported"])
        self.assertFalse(tag["canonical_tag_supported"])
        self.assertEqual(tag["tag_type"], "Other")
        self.assertEqual(tag["confidence"], 1.0)

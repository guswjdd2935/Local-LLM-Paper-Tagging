"""Offline smoke tests with a tiny randomly initialized encoder and synthetic papers."""

import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from transformers import BertConfig, BertModel, BertTokenizer

from document_embedding.search_space import TaxonomySearchEngine, build_search_space
from hierarchical import inference
from keyword_train import inference as keyword_inference
from keyword_train import train as keyword_train
from multi_head import infer_checkpoints_on_test, predict_model, run_experiment
from multi_head.scibert import infer_saved_checkpoints
from multi_head.scibert import run_experiment as scibert_run
from multi_head.utils.model_registry import MODEL_REGISTRY


def run(entrypoint, **kwargs):
    args = [entrypoint.__module__]
    for key, value in kwargs.items():
        args.append("--" + key)
        if value is not True:
            args.append(str(value))
    with patch.object(sys, "argv", args):
        entrypoint()


class ModelTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.encoder = self.root / "encoder"
        self.encoder.mkdir()
        tokens = (
            "[PAD] [UNK] [CLS] [SEP] [MASK] battery fault detection voltage sensors "
            "graph learning citation analysis satellite images flood mapping science"
        ).split()
        vocab = self.encoder / "vocab.txt"
        vocab.write_text("\n".join(tokens) + "\n", encoding="utf-8")
        # Transformers 4 and 5 use different keyword names for the vocabulary.
        tokenizer = BertTokenizer(str(vocab))
        tokenizer.save_pretrained(self.encoder)
        config = BertConfig(
            vocab_size=len(tokenizer),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
        )
        BertModel(config).save_pretrained(self.encoder)

    def test_hierarchical_search(self):
        index_dir = self.root / "index"
        build_search_space("examples/taxonomy.csv", index_dir, str(self.encoder))
        engine = TaxonomySearchEngine(index_dir)
        self.assertTrue(engine.search("Batteries"))
        run(
            inference.main,
            input="examples/papers.csv",
            model_name=self.encoder,
            search_space_dir=index_dir,
            target_row=0,
            output_dir=self.root,
            device="cpu",
            no_progress=True,
        )
        results = pd.read_csv(self.root / "faiss_hierarchy_results.csv")
        self.assertTrue(results["target_path_text"].notna().any())

    def test_keyword_training(self):
        papers = pd.concat([pd.read_csv("examples/papers.csv")] * 6, ignore_index=True)
        for idx in range(1, 6):
            papers[f"keyword_{idx}"] = ["battery", "graph", "flood"] * 6
        papers.to_csv(self.root / "keywords.csv", index=False)
        run(
            keyword_train.main,
            input=self.root / "keywords.csv",
            model_name=self.encoder,
            epochs=1,
            output_dir=self.root,
            checkpoint_dir=self.root / "ckpt",
            common_df_threshold=1.0,
            device="cpu",
            no_progress=True,
        )
        summary = json.loads((self.root / "test_summary.json").read_text("utf-8"))
        self.assertGreater(summary["test_usable_samples"], 0)
        build_search_space("examples/taxonomy.csv", self.root / "index", str(self.encoder))
        run(
            keyword_inference.main,
            input="examples/papers.csv",
            checkpoint=self.root / "ckpt/best",
            search_space_dir=self.root / "index",
            output_dir=self.root,
            device="cpu",
            no_progress=True,
            min_span_words=1,
        )
        self.assertTrue((self.root / "faiss_hierarchy_results.csv").exists())

    def labeled_papers(self):
        papers = pd.concat([pd.read_csv("examples/papers.csv")] * 5, ignore_index=True)
        for col in ("major", "middle", "minor", "detail"):
            papers[col] = ["a", "b", "c"] * 5
        paper_file = self.root / "train.xlsx"
        papers.to_excel(paper_file, index=False)
        return paper_file

    def test_scibert_pipeline(self):
        paper_file = self.labeled_papers()
        config = replace(MODEL_REGISTRY["7"], hf_model_name=str(self.encoder))
        exp = self.root / "experiments" / config.output_dir_name
        with patch.dict(MODEL_REGISTRY, {"7": config}):
            run(
                scibert_run.main,
                paper_data_path=paper_file,
                taxonomy_csv_path="examples/taxonomy.csv",
                output_root=self.root,
                debug=True,
                max_length=32,
            )
            run(
                infer_saved_checkpoints.main,
                experiment_dir=exp,
                paper_data_path=paper_file,
                epochs=1,
                max_length=32,
            )
        self.assertTrue((exp / "checkpoint_inference/loaded_checkpoint_inference_summary.csv").is_file())

    def test_train_reload_predict(self):
        paper_file = self.labeled_papers()
        config = replace(MODEL_REGISTRY["2"], hf_model_name=str(self.encoder))
        experiment = self.root / "experiments" / config.output_dir_name
        with patch.dict(MODEL_REGISTRY, {"2": config}):
            run(
                run_experiment.main,
                paper_file=paper_file,
                category_csv="examples/taxonomy.csv",
                output_root=self.root,
                debug=True,
                max_length=32,
            )
            run(infer_checkpoints_on_test.main, paper_file=paper_file, output_root=self.root, epochs=1)
            run(
                predict_model.main,
                model_id=2,
                checkpoint_dir=experiment / "best_model",
                label_encoders=experiment / "label_encoders.json",
                title="Battery sensors",
                max_length=32,
                output=self.root / "predictions.csv",
            )
        pred = pd.read_csv(self.root / "predictions.csv")
        self.assertEqual(len(pred.loc[0, "pred_full_tag"].split(" > ")), 4)
        summary = json.loads((experiment / "eval" / "reloaded_checkpoint_summary.json").read_text("utf-8"))
        self.assertFalse(summary["failures"])
        self.assertEqual(summary["results"][0]["epoch"], 1)

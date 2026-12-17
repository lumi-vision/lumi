"""Regression checks for app builds. Run with the web runtime and resources on PYTHONPATH."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from apps.web_player.backend.pipeline_adapter import skip_scene
from knowledge.rag import pdf_rag


class AppContract(unittest.TestCase):
    def test_merged_scene(self):
        first, second = "가" * 42 + ".", "나" * 42 + "."
        self.assertEqual(skip_scene([first, second]), first)
        self.assertEqual(skip_scene([first, first, second[:33] + "."]), first + " / " + second[:33] + ".")

    def test_saved_scene(self):
        self.assertEqual(skip_scene(["1.5초간 빛난다. " + "가" * 90]), "1.5초간 빛난다.")
        self.assertEqual(skip_scene(["나" * 90, "보인다."]), "보인다.")
        self.assertEqual(skip_scene(["나" * 90]), "")

    def test_player_ignores_legacy_index(self):
        folder = Path("data/hazard_subtitles/pdf_rag")
        with patch.dict(os.environ, {"LUMI_PDF_RAG_DIR": str(folder)}, clear=True), \
                patch.object(pdf_rag.sqlite3, "connect") as connect:
            self.assertIsNone(pdf_rag.index_directory(folder.parent))
            self.assertIsNone(pdf_rag.read_index(folder / "evidence.sqlite3"))
            self.assertIsNone(pdf_rag.retrieve(folder, "query", []))
            self.assertEqual(pdf_rag.retrieve_feature_passages(folder, "query", [])["hits"], [])
            connect.assert_not_called()

    def test_knowledge_lambda(self):
        folder = Path("server-index").resolve()
        with patch.dict(os.environ, {"AWS_LAMBDA_FUNCTION_NAME": "lumi-knowledge-test",
                                     "AWS_LAMBDA_RUNTIME_API": "localhost:9001",
                                     "LUMI_PDF_RAG_DIR": str(folder)}, clear=True):
            self.assertEqual(pdf_rag.index_directory(Path("data")), folder)


if __name__ == "__main__":
    unittest.main()

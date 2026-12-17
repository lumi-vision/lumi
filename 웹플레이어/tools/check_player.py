"""Regression checks for app builds. Run with the web runtime and resources on PYTHONPATH."""
import os
import ast
from pathlib import Path
import unittest
from unittest.mock import patch

from apps.web_player.backend.pipeline_adapter import skip_scene, skip_reason
from apps.web_player.backend.hazard_chat import ChatPlan, chat_response, DangerSegment
from core.engine.catalog import R2_ID, DL_ID
from knowledge.rag import pdf_rag


class AppContract(unittest.TestCase):
    def test_merged_scene(self):
        first, second = "가" * 42 + ".", "나" * 42 + "."
        self.assertEqual(skip_scene([first, second]), first)
        self.assertEqual(skip_scene([first, first, second[:33] + "."]), first + " / " + second[:33] + ".")

    def test_same_scene_different_words(self):
        first = "무대 위 여러 사람이 춤추는 가운데 배경과 바닥에 흑백 기하학 무늬가 반복됨"
        other = "검은색과 흰색 대조 무늬 배경에서 여러 사람이 춤추고 노래함"
        self.assertEqual(skip_scene([first, other]), first)
        self.assertEqual(skip_scene([first, other, "관객이 손을 흔든다."]), first + " / 관객이 손을 흔든다.")
        self.assertEqual(skip_scene(["차가 지나간다.", "차가 지나간다!"]), "차가 지나간다.")

    def test_repeated_background(self):
        scene = "무대 위 여러 명이 춤추는 가운데 배경과 바닥에 흑백 기하학 무늬가 반복됨"
        detail = "무대 배경과 바닥에 강한 흑백 기하학 무늬가 반복되어 나타남"
        self.assertEqual(skip_scene([scene, detail]), scene)
        self.assertEqual(skip_scene([scene, "화면에 자동차가 나타남"]), scene + " / 화면에 자동차가 나타남")

    def test_changed_events(self):
        for actions in [("춤춘다", "멈춘다"), ("왼쪽으로 걷는다", "오른쪽으로 걷는다"),
                        ("손을 흔든다", "손을 흔들지 않는다"), ("문이 열린다", "문이 닫힌다")]:
            lines = ["밝은 무대 배경 앞에서 한 사람이 " + action for action in actions]
            self.assertEqual(skip_scene(lines), " / ".join(lines))
        self.assertEqual(len(skip_scene(["가" * 39, "나" * 38])), 80)
        self.assertEqual(skip_scene(["가" * 39, "나" * 39]), "가" * 39)

    def test_skip_reason(self):
        both = skip_reason(["정적 공간 패턴", "동적 공간 패턴"], ["첫째", "둘째"])
        self.assertEqual(both.count("건너뛰었어요"), 1)
        self.assertIn("움직", both)
        self.assertEqual(skip_reason(["휘도 플래시", "동적 공간 패턴"], ["밝기", "무늬"]), "밝기 무늬")

    def test_pattern_criteria(self):
        config = Path(__file__).resolve().parents[1] / "models/R2/vdcoreps/config.py"
        values = {n.target.id: n.value.value for n in ast.walk(ast.parse(config.read_text("utf8")))
                  if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
                  and isinstance(n.value, ast.Constant)}
        self.assertEqual((values["pattern_area_min"], values["dynamic_pattern_area_min"]), (0.4, 0.25))
        question = "공간 패턴의 탐지 기준은 무엇인가요?"
        data = ("공간 패턴 구현 기준 (혼합)\n- 무늬가 차지하는 면적: 무늬 면적 40% 초과 · 근거 ITU-4\n"
                + "- 명암 쌍 수 6쌍 이상\n" * 8 + "- 움직이는 무늬 면적 25% 초과 · 근거 ITU-4")
        plan = ChatPlan("type", {"question": question}, model_id=R2_ID)
        answer = chat_response({"mode": "retrieved", "text": data}, plan)
        self.assertIn("정지한 무늬는 화면의 40% 초과", answer["text"])
        self.assertIn("움직이는 무늬는 화면의 25% 초과", answer["text"])
        self.assertLessEqual(len(answer["text"]), 600)
        self.assertEqual(answer["full_text"].count("ITU-4"), 2)
        for kind, area in [("동적", "25%"), ("정적", "40%")]:
            segment = DangerSegment(start=0, end=1, risk=kind + " 공간 패턴")
            plan = ChatPlan("segment", {"question": "왜 위험해요?"}, model_id=R2_ID, segment=segment)
            answer = chat_response({"mode": "retrieved", "text": data * 10}, plan)
            self.assertIn(area, answer["text"].splitlines()[0])
            self.assertLessEqual(len(answer["text"]), 600)

    def test_pattern_record_without_rules(self):
        segment = DangerSegment(start=0, end=0.042, risk="정적 공간 패턴")
        plan = ChatPlan("segment", {"question": "이 장면이 왜 위험한가요?"}, model_id=R2_ID, segment=segment)
        text = "0–0.042초 · 공간 패턴 검출\\n판정 엔진 측정 · 표본의 화면 점유율 중앙값은 83.85%입니다."
        answer = chat_response({"mode": "retrieved", "text": text}, plan)["text"]
        self.assertIn("정지한 무늬는 화면의 40% 초과", answer.splitlines()[0])
        self.assertIn("움직이는 무늬는 화면의 25% 초과", answer.splitlines()[1])
        self.assertIn(text, answer)
        plan.arguments["question"] = "관련 논문을 알려주세요."
        self.assertEqual(chat_response({"mode": "retrieved", "text": text}, plan)["text"], text)

    def test_no_false_area_rules(self):
        for model, mode, text in [(DL_ID, "retrieved", "공간 패턴 확률 0.8"),
                                   (R2_ID, "retrieved", "휘도 플래시 면적 25% 초과"),
                                   (R2_ID, "clarify", "공간 패턴의 어떤 부분이 궁금한가요?")]:
            plan = ChatPlan("type", {"question": "공간 패턴 25%와 40% 차이"}, model_id=model)
            self.assertEqual(chat_response({"mode": mode, "text": text}, plan)["text"], text)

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

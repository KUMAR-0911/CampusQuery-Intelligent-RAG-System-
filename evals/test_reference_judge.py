import unittest
from unittest.mock import Mock, patch

from langchain_groq import ChatGroq
from langsmith.evaluation import EvaluationResult

from reference_judge import build_judge, grade_answer


class ReferenceJudgeTests(unittest.TestCase):
    def test_percentage_and_prompt(self):
        model = ChatGroq(model="openai/gpt-oss-120b", groq_api_key="offline")
        with patch.object(ChatGroq, "with_structured_output") as structured:
            structured.return_value.invoke.return_value = {
                "score": 0.7364, "reasoning": "Missing an exception."
            }
            feedback = grade_answer(build_judge(model), {"question": "How long?"},
                                    {"answer": "Seven days."},
                                    {"answer": "One week unless extended."})
            prompt = str(structured.return_value.invoke.call_args)
            for value in ("How long?", "Seven days.", "One week unless extended."):
                self.assertIn(value, prompt)
            self.assertEqual(structured.call_args.args[0]["properties"]["score"]["type"], "number")
            result = EvaluationResult(**feedback)
            self.assertEqual(result.score, 73.64)
            self.assertEqual(result.comment, "Missing an exception.")
            self.assertEqual(result.key, "reference_match_pct")

    def test_groq_request_uses_json_without_tool_choice(self):
        model = ChatGroq(model="openai/gpt-oss-120b", groq_api_key="offline")
        with patch.object(model.client, "create") as create:
            create.return_value = {"choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content":
                            '{"reasoning":"Both groups mentioned.","score":1.0}'}}]}
            feedback = grade_answer(build_judge(model), {"question": "Which groups?"},
                                    {"answer": "NSS and NCC"}, {"answer": "NSS, NCC"})
            request = create.call_args.kwargs
            self.assertNotIn("tool_choice", request)
            self.assertNotIn("tools", request)
            fmt = request["response_format"]
            self.assertEqual(fmt["type"], "json_schema")
            self.assertTrue(fmt["json_schema"]["strict"])
            self.assertFalse(fmt["json_schema"]["schema"]["additionalProperties"])
            self.assertEqual(feedback["score"], 100)

    def test_invalid_grade(self):
        for value in (True, -0.1, 1.1, float("nan"), None):
            with self.assertRaises(ValueError):
                grade_answer(Mock(return_value={"score": value}), {"question": "Q"},
                             {"answer": "A"}, {"answer": "R"})

    def test_missing_reference(self):
        judge = Mock()
        with self.assertRaises(ValueError):
            grade_answer(judge, {"question": "Q"}, {"answer": "A"}, {})
        judge.assert_not_called()

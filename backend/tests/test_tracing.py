import unittest
from unittest.mock import Mock, patch
import tracing


class TracingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", LANGSMITH_TRACING="true", LANGSMITH_API_KEY="fake"))
        self.trace = self.enterContext(patch("tracing.trace"))
        self.run = self.trace.return_value.__enter__.return_value

    def test_private_payload(self):
        @tracing.traced("Chat")
        def chat(question):
            return {"allowed": True, "answer": question, "sources": [question]}
        self.assertEqual(chat("private")["answer"], "private")
        self.assertNotIn("private", str(self.trace.mock_calls))
        self.run.end.assert_called_once_with(outputs={"allowed": True, "source_count": 1})

    def test_error_redaction(self):
        @tracing.traced("Cloudflare answer")
        def fail():
            raise ValueError("private")
        with self.assertRaisesRegex(ValueError, "private"):
            fail()
        self.run.end.assert_called_once_with(error="ValueError")
        self.assertNotIn("private", str(self.trace.mock_calls))

    def test_trace_failure_does_not_repeat_request(self):
        self.run.end.side_effect = RuntimeError()
        call = Mock(return_value="ok")
        self.assertEqual(tracing.traced("Cloudflare answer")(call)(), "ok")
        call.assert_called_once()

    @patch.dict("os.environ", LANGSMITH_API_KEY="")
    def test_missing_key(self):
        self.assertEqual(tracing.traced("Chat")(str)("ok"), "ok")
        self.trace.assert_not_called()

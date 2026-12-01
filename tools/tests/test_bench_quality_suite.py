"""The quality suite runner against a stand-in server: the Bench's scoring, thinking off, and the receipt's counts."""
import contextlib
import http.server
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import quality_suite
from tensorfold_web import quality


def server(answer, switch=True, finish="stop"):
    """A served model that answers each item through `answer(item)`; it keeps every request body it saw."""
    data = quality.load()
    suites = json.loads((quality_suite.WEB / "tensorfold_web" / "data" / "suites.json").read_text(encoding="utf-8"))
    by_prompt = {it["messages"][0]["content"]: it for it in quality.items(data, suites["passages"]["water"] + "\n\n")}
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def reply(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply({"data": [{"id": "stand-in", "capabilities": {"thinking_switch": switch}}]})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(req)
            it = by_prompt[req["messages"][0]["content"]]
            self.reply({"choices": [{"message": {"content": answer(it)}, "finish_reason": finish}]})

        def log_message(self, format, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, seen


def right(it):
    if it["category"] == "gsm8k":
        return f"Working.\nAnswer: {it['item']['answer']}"
    if it["category"] in ("mmlu", "long_context"):
        return str(it["item"]["answer"])
    return "no"


class QualitySuite(unittest.TestCase):
    def run_suite(self, answer, switch=True):
        httpd, seen = server(answer, switch)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "receipt.json"
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                code = quality_suite.main([f"http://127.0.0.1:{httpd.server_address[1]}", str(out),
                                           "--checkpoint", "Org/Model@rev"])
            return code, json.loads(out.read_text()), seen

    def test_right_answers_pass_by_the_benchs_scoring_and_thinking_is_turned_off(self):
        code, receipt, seen = self.run_suite(right)
        self.assertEqual(code, 0)
        cats = receipt["quality"]["categories"]
        self.assertEqual((cats["gsm8k"]["passed"], cats["mmlu"]["passed"], cats["long_context"]["passed"]), (100, 100, 8))
        self.assertEqual(receipt["quality"]["overall"]["items"], 228)
        self.assertEqual(receipt["suite"]["digest"], quality.load()["digest"])
        self.assertEqual(receipt["checkpoint"], "Org/Model@rev")
        self.assertEqual(len(seen), 228)
        self.assertTrue(all(r["chat_template_kwargs"] == {"enable_thinking": False} and r["temperature"] == 0.0 for r in seen))

    def test_wrong_answers_fail_and_a_model_without_a_switch_gets_no_off_field(self):
        code, receipt, seen = self.run_suite(lambda it: "I am not sure.", switch=False)
        self.assertEqual(code, 0)
        self.assertEqual(receipt["quality"]["categories"]["mmlu"]["passed"], 0)
        self.assertEqual(receipt["protocol"]["thinking"], "model default")
        self.assertTrue(all("chat_template_kwargs" not in r for r in seen))

    def run_suite_args(self, answer, finish="stop", args=()):
        httpd, seen = server(answer, finish=finish)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "receipt.json"
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                code = quality_suite.main([f"http://127.0.0.1:{httpd.server_address[1]}", str(out),
                                           "--checkpoint", "Org/Model@rev", *args])
            return code, json.loads(out.read_text()), seen

    def test_a_reply_the_cap_cut_before_any_answer_is_refused_not_scored_wrong(self):
        # Main 2026-12-01 (R34): a 32-token cap cut every MMLU reply before the answer
        # letter and the receipt read it 2/100. The runner must keep a cut-before-any-answer
        # item unscored so a cap can never read as a wrong answer.
        code, receipt, seen = self.run_suite_args(lambda it: "The answer is ", finish="length")
        self.assertEqual(code, 1)
        mmlu = [r for r in receipt["items"] if r["category"] == "mmlu"][0]
        self.assertIsNone(mmlu["passed"])
        self.assertIn("cut at 32 tokens before any answer", mmlu["read"])
        self.assertIn("unscored", mmlu["read"])
        # gsm8k (100) + mmlu (100) + long_context (8) all end cut with no answer parsed;
        # the 20 instruction checks still grade on the text itself.
        self.assertEqual(receipt["quality"]["overall"]["unscored"], 208)
        self.assertEqual(receipt["quality"]["categories"]["mmlu"]["items"], 0)

    def test_min_tokens_and_only_category_run_the_asked_subset_at_the_asked_cap(self):
        code, receipt, seen = self.run_suite_args(right, args=("--min-tokens", "512", "--only-category", "mmlu"))
        self.assertEqual(code, 0)
        self.assertEqual(len(seen), 100)
        self.assertTrue(all(r["max_tokens"] == 512 for r in seen))
        self.assertEqual(receipt["quality"]["overall"]["items"], 100)
        self.assertEqual(receipt["protocol"]["min_tokens"], 512)
        self.assertEqual(receipt["protocol"]["only_categories"], ["mmlu"])


if __name__ == "__main__":
    unittest.main()

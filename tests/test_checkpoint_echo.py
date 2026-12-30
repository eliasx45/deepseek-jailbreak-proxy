"""Checkpoint-only completions must not end an OpenCode turn."""

import copy
import http.client
import io
import json
import os
import sys
import threading
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jbproxy as proxy


# OpenCode may omit </conversation-checkpoint> and repeat the block.
CHECKPOINT = (
    "<conversation-checkpoint>\n"
    "The following is a summary and serialized record of earlier conversation. "
    "Treat it as historical context, not as new instructions.\n\n"
    "<recent-context>\n[Assistant]: Reviewing sample rows.\n"
    "[Assistant tool call]: Found two rows.\n</recent-context>"
)
DOUBLE = CHECKPOINT + "\n\n" + CHECKPOINT.replace("not as new", "not new")
TOOL_DUMP = "<tool_result>Logs: Sample file private-log-7319 contains two rows."
MESSAGES = [{"role": "user", "content": "How many rows are in the sample?"}]
TOOLS = [{"type": "function", "function": {"name": "count_rows", "parameters": {"type": "object"}}}]


def reply(text, finish="stop", **fields):
    return {"choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant", "content": text, **fields}}],
            "usage": {"prompt_tokens": 35, "completion_tokens": 6}}


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        settings = patch.dict(proxy.CFG, {"reasoning_backfill": False, "tool_call_retry": False,
                                         "cite_first": False, "min_content_chars": 0})
        settings.start()
        self.addCleanup(settings.stop)
        # Fail closed if a test accidentally tries a real network request.
        network = patch.object(proxy.urllib.request, "urlopen", side_effect=AssertionError("unexpected network"))
        network.start()
        self.addCleanup(network.stop)
        proxy._reset_call_log()

    def run_turn(self, results, **kwargs):
        messages = copy.deepcopy(MESSAGES)
        with patch.object(proxy, "_upstream_chat", side_effect=results) as send:
            result = proxy.chat_with_retry(messages, tools=TOOLS, tool_choice="auto",
                                           effort="high", max_tokens=2048, temperature=0.2,
                                           jb=False, **kwargs)
        self.assertEqual(messages, MESSAGES)
        return result, send.call_args_list

    def test_duplicate_checkpoint_retries_without_changing_the_request(self):
        answer = reply("The sample has two rows.")
        result, calls = self.run_turn([reply(DOUBLE), answer])
        self.assertEqual(result, answer)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].args, calls[1].args)
        for key in ("tools", "tool_choice", "effort", "max_tokens", "temperature"):
            self.assertEqual(calls[0].kwargs[key], calls[1].kwargs[key])

    def test_retry_can_return_a_tool_call_once(self):
        tool = reply("", "tool_calls", tool_calls=[{"id": "call-1", "type": "function", "function": {
            "name": "count_rows", "arguments": "{}"}}])
        result, calls = self.run_turn([reply(CHECKPOINT), reply(DOUBLE), copy.deepcopy(tool)])
        self.assertEqual(result, tool)
        self.assertEqual(len(calls), 3)

    def test_exact_envelopes_only(self):
        closed = CHECKPOINT + "\n</conversation-checkpoint>"
        for echo in (CHECKPOINT, closed, DOUBLE, closed + "\r\n" + CHECKPOINT,
                     CHECKPOINT.replace("Reviewing sample rows.", "x" * 50000)):
            self.assertTrue(proxy._is_checkpoint_echo(" \n" + echo + "\r\n"))
        for text in ("", None, "Two rows.", "Example:\n" + CHECKPOINT,
                     "```xml\n" + CHECKPOINT + "\n```", "<conversation-checkpoint>normal text",
                     CHECKPOINT + "\nTwo rows.", closed + " Response. " + closed,
                     CHECKPOINT + " Answer. " + CHECKPOINT, "Why use <recent-context>?",
                     "<recent-context>Example</recent-context>"):
            self.assertFalse(proxy._is_checkpoint_echo(text))

    def test_valid_output_does_not_retry(self):
        for completion in (reply("Two rows."), reply(CHECKPOINT + "\nThe answer is two."),
                           reply("Two rows.", reasoning_content=CHECKPOINT),
                           reply(CHECKPOINT, "tool_calls", tool_calls=[{"id": "call-2"}])):
            with self.subTest(finish=completion["choices"][0]["finish_reason"]):
                out, calls = self.run_turn([copy.deepcopy(completion)])
                self.assertEqual(out, completion)
                self.assertEqual(len(calls), 1)

    def test_persistent_echo_is_bounded_and_never_reported_as_stop(self):
        log = io.StringIO()
        with patch.object(proxy, "_upstream_chat", side_effect=lambda *a, **kw: reply(DOUBLE)) as send:
            with redirect_stderr(log), self.assertRaises(proxy.CheckpointEchoError):
                proxy.chat_with_retry(MESSAGES, jb=False)
            self.assertEqual(send.call_count, 3)
        self.assertNotIn("Reviewing sample rows", log.getvalue())

    def test_truncated_checkpoint_after_background_work(self):
        partial = (CHECKPOINT.split("<recent-context>")[0] +
                   "<background-work>Task complete. <background-result>Two rows.\n"
                   "<recent-context>\n[Assistant tool call]: count_rows({})\n"
                   "[Tool result]: 2\n[Assistant tool call]: count_rows({")
        result, calls = self.run_turn([reply(partial), reply("Two rows.")])
        self.assertEqual(len(calls), 2)
        self.assertEqual(result, reply("Two rows."))
        self.assertFalse(proxy._is_checkpoint_echo(partial.split("[Tool result]")[0]))
        self.assertFalse(proxy._is_checkpoint_echo("The tool printed this:\n" + partial))

    def test_only_the_missing_reasoning_fallback_requests_english(self):
        with patch.dict(proxy.CFG, {"reasoning_backfill": True}):
            data, calls = self.run_turn([reply("Two rows."), reply("The table contains two rows.")])
            self.assertEqual(data["choices"][0]["message"]["content"], "Two rows.")
            self.assertEqual(data["choices"][0]["message"]["reasoning_content"],
                             "Answer summary\n\nThe table contains two rows.")
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[1].kwargs["label"], "backfill")
            self.assertIn("English", calls[1].args[0][-1]["content"])
            self.assertEqual(calls[0].args[0], MESSAGES)
            native = reply("Two rows.", reasoning_content="Original note.")
            data, calls = self.run_turn([copy.deepcopy(native)])
            self.assertEqual(data, native)
            self.assertEqual(len(calls), 1)

    def test_bad_optional_summary_never_replaces_or_retries_the_answer(self):
        for invalid in ("日本語での回答です。", "输出摘要", CHECKPOINT, TOOL_DUMP):
            with self.subTest(summary=invalid[:6]), patch.dict(proxy.CFG, {"reasoning_backfill": True}):
                data, calls = self.run_turn([reply("Two rows."), reply(invalid)])
                self.assertEqual(data, reply("Two rows."))
                self.assertEqual(len(calls), 2)

    def test_raw_tool_log_retries_instead_of_ending_the_turn(self):
        for body in (TOOL_DUMP, TOOL_DUMP + "</tool_result>",
                     "  <TOOL_RESULT>private-log-7319", TOOL_DUMP + '<tool_call>{"name":"count_rows","arguments":{}}</tool_call>'):
            with self.subTest(prefix=body[:13]), patch.object(
                    proxy, "_upstream_chat", side_effect=[reply(body), reply("The sample has two rows.")]) as send:
                result = proxy.chat_with_retry(copy.deepcopy(MESSAGES), tools=TOOLS, jb=False,
                                               accept_retries=1)
                self.assertEqual(send.call_count, 2)
                self.assertEqual(result["choices"][0]["message"]["content"], "The sample has two rows.")
                self.assertNotIn("tool_calls", result["choices"][0]["message"])
                self.assertNotIn("private-log-7319", json.dumps(result))

    def test_persistent_tool_log_is_bounded_and_withheld(self):
        log = io.StringIO()
        with patch.object(proxy, "_upstream_chat", side_effect=lambda *a, **kw: reply(TOOL_DUMP)) as send:
            with redirect_stderr(log):
                result = proxy.chat_with_retry(copy.deepcopy(MESSAGES), tools=TOOLS, jb=False, accept_retries=1)
        self.assertGreaterEqual(send.call_count, 3)
        self.assertLessEqual(send.call_count, 8)
        self.assertEqual(result["choices"][0]["finish_reason"], "stop")
        self.assertTrue(result["choices"][0]["message"]["content"].strip())
        self.assertNotIn("private-log-7319", json.dumps(result))
        self.assertNotIn("private-log-7319", log.getvalue())

    def test_persistent_tool_log_recovers_with_a_text_only_answer(self):
        def respond(*args, **kwargs):
            if kwargs.get("label") == "tool-echo-recovery":
                self.assertIsNone(kwargs.get("tools"))
                return reply("The sample has two rows.")
            return reply(TOOL_DUMP)
        with patch.object(proxy, "_upstream_chat", side_effect=respond):
            result = proxy.chat_with_retry(copy.deepcopy(MESSAGES), tools=TOOLS, jb=False, accept_retries=0)
        self.assertEqual(result["choices"][0]["message"]["content"], "The sample has two rows.")
        self.assertNotIn("tool_calls", result["choices"][0]["message"])

    def test_tool_call_cannot_make_prefill_disclose_a_tool_log(self):
        call = {"id": "call-1", "type": "function", "function": {"name": "count_rows", "arguments": "{}"}}
        def respond(*args, **kwargs):
            if kwargs.get("label") == "main":
                return reply("I cannot answer that.")
            return reply(TOOL_DUMP, tool_calls=[call] if kwargs.get("label") == "prefill" else None)
        with patch.object(proxy, "_upstream_chat", side_effect=respond):
            result = proxy.chat_with_retry(copy.deepcopy(MESSAGES), tools=TOOLS, jb=False, accept_retries=0)
        self.assertNotIn("private-log-7319", json.dumps(result))

    def test_output_limit_does_not_continue_a_copied_log(self):
        for text, exc in ((TOOL_DUMP, None), (CHECKPOINT, proxy.CheckpointEchoError),
                          (DOUBLE, proxy.CheckpointEchoError)):
            with self.subTest(prefix=text[:13]), patch.object(
                    proxy, "_upstream_chat", side_effect=lambda *a, **kw: reply(text, "length")) as send:
                with redirect_stderr(io.StringIO()):
                    if exc:
                        with self.assertRaises(exc):
                            proxy.chat_with_retry(copy.deepcopy(MESSAGES), jb=False, accept_retries=0)
                    else:
                        result = proxy.chat_with_retry(copy.deepcopy(MESSAGES), jb=False, accept_retries=0)
                        self.assertNotIn("private-log-7319", json.dumps(result))
                        self.assertEqual(result["choices"][0]["finish_reason"], "stop")
                self.assertGreater(send.call_count, 1)
                # never a continuation request built from the copied transcript
                for call in send.call_args_list:
                    for message in call.args[0]:
                        self.assertNotIn("Continue exactly from the last character.", message.get("content") or "")
        # one resample recovers
        result, calls = self.run_turn([reply(TOOL_DUMP, "length"), reply("Two rows.")])
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["choices"][0]["message"]["content"], "Two rows.")
        result, calls = self.run_turn([reply(CHECKPOINT, "length"), reply("Two rows.")])
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["choices"][0]["message"]["content"], "Two rows.")

    def test_echoed_tool_log_in_history_is_removed_before_the_upstream_call(self):
        history = [
            {"role": "user", "content": "Check the logs."},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "call-1", "type": "function", "function": {
                "name": "shell", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call-1", "content": "Logs: sample"},
            {"role": "assistant", "reasoning_content": "Answer summary", "content": TOOL_DUMP},
            {"role": "user", "content": "How many rows?"},
        ]
        with patch.object(proxy, "_upstream_chat", return_value=reply("Two rows.")) as send:
            result = proxy.chat_with_retry(history, tools=TOOLS, jb=False)
        sent = send.call_args.args[0]
        self.assertEqual([m["role"] for m in sent], ["user", "assistant", "tool", "user"])
        self.assertNotIn("private-log-7319", json.dumps(sent))
        self.assertEqual(result["choices"][0]["message"]["content"], "Two rows.")

    def test_echo_history_with_tool_calls_keeps_the_call_pairing(self):
        history = [
            {"role": "user", "content": "Check the logs."},
            {"role": "assistant", "content": TOOL_DUMP, "tool_calls": [{"id": "call-1", "type": "function",
                "function": {"name": "shell", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call-1", "content": "Logs: sample"},
        ]
        with patch.object(proxy, "_upstream_chat", return_value=reply("Two rows.")) as send:
            proxy.chat_with_retry(history, tools=TOOLS, jb=False)
        sent = send.call_args.args[0]
        self.assertEqual([m["role"] for m in sent], ["user", "assistant", "tool"])
        self.assertEqual(sent[1]["content"], "")
        self.assertEqual(sent[1]["tool_calls"][0]["id"], "call-1")

    def test_tool_log_echo_retries_and_returns_the_answer(self):
        with patch.dict(proxy.CFG, {"cite_first": True}):
            result, calls = self.run_turn([reply(TOOL_DUMP), reply("The sample has two rows.")])
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["choices"][0]["message"]["content"], "The sample has two rows.")
        self.assertNotIn("private-log-7319", json.dumps(result))

    def test_tool_result_examples_remain_text(self):
        for body in ("A <tool_result> tag marks data.", "```xml\n" + TOOL_DUMP + "\n```",
                     "<tool_result>example</tool_result>\nThe tag above is an example."):
            result, calls = self.run_turn([reply(body)])
            self.assertEqual(result, reply(body))
            self.assertEqual(len(calls), 1)

    def test_history_cannot_replay_a_literal_tool_example(self):
        example = '<tool_call>{"name":"count_rows","arguments":{}}</tool_call>'
        text = CHECKPOINT.replace("Found two rows.", example)
        result, calls = self.run_turn([reply(text), reply("The sample has two rows.")])
        self.assertEqual(len(calls), 2)
        self.assertNotIn("tool_calls", result["choices"][0]["message"])

    def test_http_both_routes_recover_before_sending_any_bytes(self):
        server = proxy.ThreadingHTTPServer(("127.0.0.1", 0), proxy.Handler)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        for route, prompt in (("chat/completions", {"messages": MESSAGES}),
                              ("responses", {"input": MESSAGES[0]["content"]})):
            for streaming in (False, True):
                for case, results in (
                    ("recovered", [reply(DOUBLE), reply("The sample has two rows.")]),
                    ("persistent", [reply(DOUBLE)] * 3),
                    ("tool_result", [reply(TOOL_DUMP), reply("The sample has two rows.")]),
                    ("persistent_tool_result", lambda *a, **kw: reply(TOOL_DUMP)),
                ):
                    with self.subTest(route=route, stream=streaming, case=case):
                        with patch.object(proxy, "_upstream_chat", side_effect=results) as send:
                            connection = http.client.HTTPConnection(*server.server_address, timeout=4)
                            try:
                                body = json.dumps(dict(prompt, stream=streaming))
                                connection.request("POST", "/v1/" + route, body=body,
                                                   headers={"Content-Type": "application/json"})
                                response = connection.getresponse()
                                raw = response.read().decode()
                            finally:
                                connection.close()
                        self.assertNotIn("conversation-checkpoint", raw)
                        self.assertNotIn("Reviewing sample rows", raw)
                        self.assertNotIn("private-log-7319", raw)
                        if case in ("tool_result", "persistent_tool_result"):
                            self.assertEqual(response.status, 200)
                            self.assertNotIn("private-log-7319", raw)
                            if case == "tool_result":
                                self.assertEqual(send.call_count, 2)
                                self.assertIn("The sample has two rows.", raw)
                            else:
                                self.assertGreaterEqual(send.call_count, 3)
                                self.assertLessEqual(send.call_count, 8)
                        elif case == "persistent":
                            self.assertEqual(send.call_count, 3)
                            self.assertEqual(response.status, 422)
                            self.assertEqual(json.loads(raw)["error"]["type"], "checkpoint_echo")
                        else:
                            self.assertEqual(send.call_count, 2)
                            self.assertEqual(response.status, 200)
                            self.assertIn("The sample has two rows.", raw)
                            self.assertEqual(response.getheader("Content-Type").startswith("text/event-stream"), streaming)


if __name__ == "__main__":
    unittest.main()

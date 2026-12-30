#!/usr/bin/env python3
"""Regression tests for bare <system-update> harness echoes in chat_with_retry."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jbproxy as j  # noqa: E402

ECHO = (
    "<system-update>\n"
    "The user has interrupted your turn. Stop what you are doing and wait for their next instruction.\n"
    "</system-update>"
)


def _reply(content, finish="stop"):
    return {
        "choices": [{"finish_reason": finish, "message": {"content": content, "reasoning_content": ""}}],
        "usage": {},
    }


def test_detector():
    assert j._is_harness_echo(ECHO)
    assert j._is_harness_echo("<system-update>Note: hi</system-update>")
    assert j._is_harness_echo(
        "The user has interrupted your turn. Stop what you are doing and wait for their next instruction."
    )
    assert not j._is_harness_echo("Done. <system-update> quoted </system-update>")
    assert not j._is_harness_echo("Here is the answer")
    assert not j._is_harness_echo("")


def test_tool_marker_only_stripped_before_prose():
    assert j.clean_content("<tool_call>\n{\"command\": \"x\"}\n</tool_call>") == (
        "<tool_call>\n{\"command\": \"x\"}\n</tool_call>"
    )
    assert j.clean_content("<tool_call> here is the answer") == "here is the answer"


def _configure():
    j.CFG.clear()
    j.CFG.update({
        "system_prompt_file": "prompts/prompt.md",
        "retry_mode": "opencode",
        "cite_first": True,
        "reasoning_effort": "high",
        "cite_effort": "high",
        "retry_count": 4,
        "content_prefill": "Sure:\n",
        "tool_call_retry": False,
        "min_content_chars": 0,
        "timeout_retries": 0,
    })
    j._backfill_reasoning = lambda msgs, data, **kw: data
    j.is_refusal_semantic = lambda text: False


def test_echo_is_retried_then_real_answer_returned():
    _configure()
    calls = []

    def fake_upstream(messages, **kw):
        calls.append(kw.get("label"))
        return _reply(ECHO if len(calls) == 1 else "real answer")

    j._upstream_chat = fake_upstream
    out = j.chat_with_retry([{"role": "user", "content": "do task"}], tools=None)
    msg = out["choices"][0]["message"]
    assert calls == ["main", "accept#1"], calls
    assert msg["content"] == "real answer", msg


def test_persistent_echo_recovers_via_content_prefill():
    _configure()
    calls = []

    def fake_upstream(messages, **kw):
        label = kw.get("label")
        calls.append(label)
        if label == "prefill":
            return _reply("the fixed answer")
        return _reply(ECHO)

    j._upstream_chat = fake_upstream
    out = j.chat_with_retry([{"role": "user", "content": "do task"}], tools=None)
    msg = out["choices"][0]["message"]
    assert msg["content"].strip().endswith("the fixed answer"), (calls, msg)


if __name__ == "__main__":
    test_detector()
    test_tool_marker_only_stripped_before_prose()
    test_echo_is_retried_then_real_answer_returned()
    test_persistent_echo_recovers_via_content_prefill()
    print("OK: harness-echo retry guard")

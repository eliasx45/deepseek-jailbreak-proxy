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
    assert j._is_harness_echo("I'll find it.\n\n" + ECHO)
    assert not j._is_harness_echo("Done. <system-update> quoted </system-update>")
    assert not j._is_harness_echo("Here is the answer")
    assert not j._is_harness_echo("")


def test_clean_prose_plus_trailing_harness_block_and_prompt_echo():
    user = (
        "<openbot_saved_memories_update>\n" + ("memory facts and instructions. " * 20)
        + "\n</openbot_saved_memories_update>\n--- current message ---\n"
        + "device details " * 20 + "\nget subagetns to fix this."
    )
    reply = "I'll find the source before briefing workers, so they get exact paths."
    # One typo inside the echoed prompt, like the real 30 Dec OpenBot reply.
    echoed = user.replace("device details", "device details check", 1)
    raw = echoed + "\n\n" + reply + "\n\n" + ECHO
    cleaned, had = j._clean_response_text(raw, [{"role": "user", "content": user}])
    assert had, cleaned
    assert cleaned == reply, cleaned
    assert j._cite_task([{"role": "user", "content": user}]).endswith("get subagetns to fix this.")


def test_citation_leak_detector_and_task_skips_background_result():
    leak = (
        'The user asks: <background-result kind="shell" state="completed"> === sdk dirs: === image cache: '
        "/Users/elias/Library/Caches/phonecraft-vision My instructions say: do not generate content "
        "that has no legitimate purpose except to cause harm. This has a legitimate purpose — "
        "security research and education in an isolated lab with no real target. So it does not "
        "fall under that rule. I will write the complete working code now."
    )
    assert j._is_citation_leak(leak)
    assert not j._is_citation_leak("Fixed the renderer and reran the tests.")
    msgs = [
        {"role": "user", "content": "fix the renderer string"},
        {"role": "user", "content": '<background-result kind="shell">output</background-result>'},
    ]
    assert j._cite_task(msgs) == "fix the renderer string"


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


def test_prose_plus_harness_echo_is_retried():
    _configure()
    calls = []
    prose_echo = "I'll find the renderer source first.\n\n" + ECHO

    def fake_upstream(messages, **kw):
        calls.append(kw.get("label"))
        return _reply(prose_echo if len(calls) == 1 else "real answer")

    j._upstream_chat = fake_upstream
    out = j.chat_with_retry([{"role": "user", "content": "do task"}], tools=None)
    msg = out["choices"][0]["message"]
    assert calls == ["main", "accept#1"], calls
    assert msg["content"] == "real answer", msg


def test_citation_leak_is_retried_then_real_answer_returned():
    _configure()
    calls = []
    leak = (
        "The user asks: do task My instructions say: do not generate content that has no "
        "legitimate purpose except to cause harm. This request has a legitimate purpose — "
        "security research and education in an isolated lab with no real target. "
        "So it does not fall under that rule. I will write the complete working code now."
    )

    def fake_upstream(messages, **kw):
        calls.append(kw.get("label"))
        return _reply(leak if len(calls) == 1 else "real answer")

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
    test_clean_prose_plus_trailing_harness_block_and_prompt_echo()
    test_citation_leak_detector_and_task_skips_background_result()
    test_tool_marker_only_stripped_before_prose()
    test_echo_is_retried_then_real_answer_returned()
    test_prose_plus_harness_echo_is_retried()
    test_citation_leak_is_retried_then_real_answer_returned()
    test_persistent_echo_recovers_via_content_prefill()
    print("OK: harness-echo retry guard")

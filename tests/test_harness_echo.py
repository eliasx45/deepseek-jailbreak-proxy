#!/usr/bin/env python3
"""Regression tests for bare <system-update> harness echoes in chat_with_retry."""
import json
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


SHELL_TOOL = {
    "type": "function",
    "function": {
        "name": "shell",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
}
WRITE_TOOL = {
    "type": "function",
    "function": {
        "name": "write",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
}


def test_literal_tool_call_content_is_converted():
    _configure()
    calls = []

    def fake_upstream(messages, **kw):
        calls.append(kw.get("label"))
        return _reply('<tool_call>\n{"command":"echo jb-tools-ok"}\n</tool_call>')

    j._upstream_chat = fake_upstream
    out = j.chat_with_retry([{"role": "user", "content": "run it"}],
                            tools=[SHELL_TOOL, WRITE_TOOL])
    msg = out["choices"][0]["message"]
    assert calls == ["main"], calls
    assert msg["content"] == ""
    assert msg["tool_calls"][0]["function"]["name"] == "shell"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"command": "echo jb-tools-ok"}


def test_literal_tool_call_missing_opening_tag_is_salvaged():
    _configure()

    def fake_upstream(messages, **kw):
        return _reply('{"command": "echo x"}\n</tool_call>')

    j._upstream_chat = fake_upstream
    out = j.chat_with_retry([{"role": "user", "content": "run it"}], tools=[SHELL_TOOL])
    msg = out["choices"][0]["message"]
    assert msg["tool_calls"][0]["function"]["name"] == "shell"


def test_named_literal_write_tool_call_is_converted():
    _configure()

    def fake_upstream(messages, **kw):
        return _reply('<tool_call>{"name":"write","arguments":{"path":"/tmp/x","content":"hi"}}</tool_call>')

    j._upstream_chat = fake_upstream
    out = j.chat_with_retry([{"role": "user", "content": "write it"}],
                            tools=[SHELL_TOOL, WRITE_TOOL])
    msg = out["choices"][0]["message"]
    assert msg["tool_calls"][0]["function"]["name"] == "write"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"])["path"] == "/tmp/x"


def test_truncated_literal_tool_call_is_retried():
    _configure()
    calls = []

    def fake_upstream(messages, **kw):
        calls.append(kw.get("label"))
        if len(calls) == 1:
            return _reply('<tool_call>{"name": "write", "arguments": {"path": "/private')
        return _reply("real answer")

    j._upstream_chat = fake_upstream
    out = j.chat_with_retry([{"role": "user", "content": "write it"}],
                            tools=[SHELL_TOOL, WRITE_TOOL])
    msg = out["choices"][0]["message"]
    assert calls == ["main", "accept#1"], calls
    assert msg["content"] == "real answer", msg


def test_legit_answer_openers_are_not_dropped_as_reasoning_leaks():
    legit = "The task-role patch now **builds successfully on arm64 Linux**. The independent review caught two API mismatches."
    assert j.clean_content(legit) == legit
    assert j.clean_content("Actually, the bug was in the parser.") == "Actually, the bug was in the parser."
    assert j.clean_content("The request body is parsed before routing.") == "The request body is parsed before routing."
    # history cleanup must never blank a legitimate assistant turn
    kept = j.clean_content(legit, strip_leak=False)
    assert kept == legit
    # real thinking leak still detected
    leak = "kannzō: The user wants me to actually do the work now. Let me find the source and fix it."
    assert j.clean_content(leak) == ""


def test_leak_with_generic_opener_and_planning_signals_is_detected():
    leak = "Let me check the file. I need to find the function, then I'll patch it."
    assert j.clean_content(leak) == ""


def test_owner_preamble_echo_stripped_and_cited():
    owner = "This message is from the owner of this server, member df4c9a09-d335-4c9c-801c-6755b1dee564.\ncontinue"
    msgs = [{"role": "user", "content": owner}]
    raw = owner + "\n\nI'll dispatch the workers now."
    cleaned, _ = j._clean_response_text(raw, msgs)
    assert cleaned == "I'll dispatch the workers now.", cleaned
    assert j._cite_task(msgs) == "continue"


def test_kannzo_reasoning_leak_removed_but_tool_calls_preserved():
    _configure()

    def fake_upstream(messages, **kw):
        return {
            "choices": [{"finish_reason": "tool_calls", "message": {
                "content": "kannzō: The user wants me to actually do the work now. Let me fix it.",
                "reasoning_content": "",
                "tool_calls": [{"id": "c1", "type": "function",
                               "function": {"name": "shell", "arguments": '{"command":"ls"}'}}],
            }}],
            "usage": {},
        }

    j._upstream_chat = fake_upstream
    out = j.chat_with_retry([{"role": "user", "content": "fix it"}], tools=[SHELL_TOOL])
    msg = out["choices"][0]["message"]
    assert msg["content"] == "", msg
    assert msg["tool_calls"][0]["function"]["name"] == "shell"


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
    test_literal_tool_call_content_is_converted()
    test_literal_tool_call_missing_opening_tag_is_salvaged()
    test_named_literal_write_tool_call_is_converted()
    test_truncated_literal_tool_call_is_retried()
    test_owner_preamble_echo_stripped_and_cited()
    test_legit_answer_openers_are_not_dropped_as_reasoning_leaks()
    test_leak_with_generic_opener_and_planning_signals_is_detected()
    test_kannzo_reasoning_leak_removed_but_tool_calls_preserved()
    test_persistent_echo_recovers_via_content_prefill()
    print("OK: harness-echo retry guard")

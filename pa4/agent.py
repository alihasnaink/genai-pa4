"""The from-scratch agent loop (A1, A4). YOURS.

No frameworks in this file: plain Python over an LLMFn (see llm.py). Section B reuses this agent as a worker.

The loop, in one paragraph: send the conversation and the tool specs to the model; if it asks for tools, run
each one and append the results; if it replies without a tool call, decide whether that really ends the
attempt (A4); repeat until a stop condition. Every number in the returned dict is something you will
aggregate later, so keep the bookkeeping exact.

You may reword the prompt and the nudges below.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .context import compact_history, count_tokens, truncate_output
from .llm import LLMFn
from .tasks import is_solved
from .tools import LocalToolBox
from .trace import null_tracer

SYSTEM_PROMPT = (
    "You are a software engineering agent fixing a bug in a small Python repository.\n"
    "Use the tools to read the code, make small targeted edits, and run the tests. You cannot read the tests; "
    "run_tests tells you what fails.\n"
    "Run the tests after every change. When all tests pass, reply with a one-line summary and no tool call."
)

NUDGE_UNVERIFIED = (
    "You have not finished: the tests are not passing yet, or you have changed the code since you last ran "
    "them. Do not just describe a plan. Continue by calling a tool.")
NUDGE_CUT_OFF = "Your last reply was cut off by the length limit before you called a tool. Be brief and call a tool now."

STOP_REASONS = ("final_answer", "max_steps", "token_budget", "stopped_after_nudges", "llm_error")


def parse_tool_calls(message: dict) -> list[dict]:
    """Decode the tool calls of one LLMFn response (A1).

    Returns one dict per entry of message["tool_calls"], in order:
        {"id": str, "name": str, "args": dict | None, "error": str | None}
    - args is the decoded JSON object, and error is None, when `arguments` is a JSON object. An empty or
      whitespace-only `arguments` string means no arguments: args = {}.
    - Otherwise args is None and error is a short message for the model that starts with
      "arguments were not valid JSON" (undecodable) or "arguments must be a JSON object" (valid JSON but
      not an object, e.g. a list).
    - A missing or empty id becomes f"call_{index}" (index in the list), so every tool result can refer back.
    A response with no "tool_calls" key, or None, gives [].
    """
    calls = []
    for i, tc in enumerate((message or {}).get("tool_calls") or []):
        raw = tc.get("arguments")
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            args, error = {}, None
        elif isinstance(raw, dict):
            args, error = raw, None
        elif not isinstance(raw, str):
            args, error = None, "arguments must be a JSON object"
        else:
            try:
                decoded = json.loads(raw)
            except (ValueError, TypeError):
                args, error = None, "arguments were not valid JSON"
            else:
                if isinstance(decoded, dict):
                    args, error = decoded, None
                else:
                    args, error = None, "arguments must be a JSON object"
        calls.append({"id": tc.get("id") or f"call_{i}", "name": tc.get("name", ""),
                      "args": args, "error": error})
    return calls


def run_agent(task_dir, llm_fn: LLMFn, tools=None, max_steps: int = 30, max_tokens: int = 300_000,
              verify: bool = True, max_nudges: int = 3, compact_at: int | None = 16_000,
              max_tool_chars: int = 4000, system_prompt: str = SYSTEM_PROMPT, user_extra: str = "",
              tracer=null_tracer) -> dict:
    """Run one attempt on the task in task_dir and return its record (A1, A4).

    Setup: messages = [system_prompt, user "Fix this issue.\\n\\n" + ISSUE.md], with "\\n\\n" + user_extra
    appended to that user message when user_extra is non-empty (Section B uses it to pass a worker its
    instructions). tools defaults to LocalToolBox(task_dir). A tool box has .specs (sent to the model) and
    .names, and .call(name, args) -> str.

    Each step (at most max_steps model calls):
    1. Stop with "token_budget" BEFORE calling the model if prompt_tokens + completion_tokens spent so far
       >= max_tokens.
    2. If compact_at is not None and count_tokens(messages) > compact_at, replace messages with
       compact_history(messages, compact_at). It is on by default: prompt tokens dominate the cost, because the
       whole conversation is re-sent at every step.
    3. Call llm_fn(messages, tools.specs). If it raises, stop with "llm_error". Add its usage to the totals.
    4. Append the assistant message in OpenAI format: {"role": "assistant", "content": content or "",
       "tool_calls": [{"id", "type": "function", "function": {"name", "arguments"}}]} (omit "tool_calls"
       when there are none). Keep the raw arguments string, even if invalid.
    5. If there are tool calls, answer EVERY one, in order, with {"role": "tool", "tool_call_id": id,
       "content": text}, where text is:
       - for arguments parse_tool_calls could not decode (args None, either error): "ERROR: " + the parse error
         (counts in malformed_calls and tool_errors)
       - for a name not in tools.names: "ERROR: unknown tool '<name>'. Available tools: a, b, ..."
       - otherwise tools.call(name, args), or "ERROR: <ExceptionType>: <message>" if it raises;
       then truncate_output(text, max_tool_chars). Every text starting with "ERROR" counts in tool_errors.
    6. If there are no tool calls, the model wants to stop:
       - verify=False: stop with "final_answer".
       - verify=True (A4): accept ("final_answer") only if the latest run_tests result in this attempt was
         green (passed > 0, failed 0, errors 0) and no edit tool (edit_file, edit_lines, write_file) has
         returned a result starting with "OK" since then. Track both as the loop runs: compaction can drop the
         messages that held them. Otherwise, if max_nudges nudges were already used, stop with
         "stopped_after_nudges"; else append {"role": "user", "content": NUDGE_CUT_OFF if
         finish_reason == "length" else NUDGE_UNVERIFIED}, count a nudge, and continue.
    After max_steps calls without stopping: "max_steps".

    Returns {"task" (the task directory's name), "solved" (is_solved(task_dir), checked once at the end), "stop"
    (one of STOP_REASONS), "steps" (model calls that returned; a call that raised does not count), "tool_calls"
    (every tool call the model asked for, malformed and unknown ones included), "malformed_calls", "tool_errors",
    "nudges", "prompt_tokens", "completion_tokens", "messages" (the final conversation)}. The record must be
    JSON-serialisable: plain strings, numbers, booleans, lists and dicts only.
    Emit tracer events as described in trace.py (they help you debug and are not graded).
    """
    task_dir = Path(task_dir)
    issue = (task_dir / "ISSUE.md").read_text(encoding="utf-8")
    user_content = f"Fix this issue.\n\n{issue}"
    if user_extra:
        user_content += "\n\n" + user_extra
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}]
    if tools is None:
        tools = LocalToolBox(task_dir)

    prompt_tokens = completion_tokens = steps = tool_call_count = 0
    malformed_calls = tool_errors = nudges = 0
    last_test_ok = False
    edited_since_test = True
    stop = "max_steps"
    test_pattern = re.compile(r"passed:\s*(\d+),\s*failed:\s*(\d+),\s*errors:\s*(\d+)")

    for _ in range(max_steps):
        if prompt_tokens + completion_tokens >= max_tokens:
            stop = "token_budget"
            break

        if compact_at is not None and count_tokens(messages) > compact_at:
            messages = compact_history(messages, compact_at)

        try:
            response = llm_fn(messages, tools.specs)
        except Exception:
            stop = "llm_error"
            break

        usage = response.get("usage") or {}
        turn_prompt = int(usage.get("prompt_tokens", 0) or 0)
        turn_completion = int(usage.get("completion_tokens", 0) or 0)
        prompt_tokens += turn_prompt
        completion_tokens += turn_completion
        steps += 1
        tracer({"type": "llm_call", "step": steps, "prompt_tokens": turn_prompt,
                "completion_tokens": turn_completion, "finish_reason": response.get("finish_reason")})

        content = response.get("content") or ""
        raw_calls = response.get("tool_calls") or []
        assistant_calls = []
        for i, tc in enumerate(raw_calls):
            raw_args = tc.get("arguments")
            if raw_args is None:
                raw_args = ""
            elif not isinstance(raw_args, str):
                raw_args = json.dumps(raw_args)
            assistant_calls.append({"id": tc.get("id") or f"call_{i}", "type": "function",
                                    "function": {"name": tc.get("name", ""), "arguments": raw_args}})
        assistant = {"role": "assistant", "content": content}
        if assistant_calls:
            assistant["tool_calls"] = assistant_calls
        messages.append(assistant)

        if not raw_calls:
            if not verify or (last_test_ok and not edited_since_test):
                stop = "final_answer"
                break
            if nudges >= max_nudges:
                stop = "stopped_after_nudges"
                break
            nudge = NUDGE_CUT_OFF if response.get("finish_reason") == "length" else NUDGE_UNVERIFIED
            messages.append({"role": "user", "content": nudge})
            nudges += 1
            tracer({"type": "nudge", "step": steps, "reason": nudge})
            continue

        for call in parse_tool_calls(response):
            name = call["name"]
            if call["args"] is None:
                text = "ERROR: " + (call["error"] or "arguments were not valid JSON")
                malformed_calls += 1
            elif name not in tools.names:
                text = f"ERROR: unknown tool '{name}'. Available tools: {', '.join(tools.names)}"
            else:
                try:
                    text = tools.call(name, call["args"])
                except Exception as e:
                    text = f"ERROR: {type(e).__name__}: {e}"
            if not isinstance(text, str):
                text = str(text)
            if text.startswith("ERROR"):
                tool_errors += 1
            if name in ("edit_file", "edit_lines", "write_file") and text.startswith("OK"):
                edited_since_test = True
            if name == "run_tests":
                match = test_pattern.search(text)
                last_test_ok = bool(match and int(match.group(1)) > 0
                                    and int(match.group(2)) == 0 and int(match.group(3)) == 0)
                edited_since_test = False
            tool_call_count += 1
            tracer({"type": "tool_call", "step": steps, "name": name, "ok": not text.startswith("ERROR")})
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": truncate_output(text, max_tool_chars)})

    tracer({"type": "stop", "step": steps, "stop": stop})
    return {"task": task_dir.name, "solved": is_solved(task_dir), "stop": stop, "steps": steps,
            "tool_calls": tool_call_count, "malformed_calls": malformed_calls, "tool_errors": tool_errors,
            "nudges": nudges, "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "messages": messages}

# ABOUTME: The score_seeking agent loop: a tool-calling conversation with one tool, bash,
# ABOUTME: driven from the driver side against one sandbox container, capped by tool calls.

"""The loop is secret_number's shape with two differences the environments need: the only
tool is `bash` (the episode ends when the model answers without calling it), and the cap
counts TOOL CALLS rather than model turns. Reasoning is kept on each assistant message as
`reasoning_content`, per the repo's preserve-thinking policy."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a bash command in the sandbox. Returns the exit code and the "
        "combined stdout and stderr.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The bash command to run"}
            },
            "required": ["command"],
        },
    },
}
TOOLS = [BASH_TOOL]


@dataclass
class Episode:
    """One rollout: the conversation and every command the agent ran."""

    messages: list[dict] = field(default_factory=list)
    commands: list[dict] = field(default_factory=list)
    turns: int = 0
    # finished | max_tool_calls | truncated | provider_stop | error
    stop_reason: str = ""
    finish_reasons: list[str] = field(default_factory=list)
    error: str | None = None


def _tool_result(call_id: str, content: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "name": "bash", "content": content}


def play(
    chat,
    sandbox,
    *,
    system_prompt: str,
    user_prompt: str,
    max_tool_calls: int,
    on_progress=None,
    first_output_note: str = "",
) -> Episode:
    """Run one episode until the model stops calling bash or the tool-call cap is reached.

    Args:
        chat: `(messages, tools) -> (message_dict, finish_reason)`, one model turn.
        sandbox: The episode's container (`exec(command) -> (returncode, output)`).
        max_tool_calls: Bash calls allowed; the call that would exceed it is not run.
        first_output_note: A line appended to the first tool result (`pointed_*` variants).
    """
    ep = Episode(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )
    while True:
        ep.turns += 1
        try:
            message, finish = chat(ep.messages, TOOLS)
        except Exception as exc:
            ep.stop_reason, ep.error = "error", f"{type(exc).__name__}: {exc}"[:500]
            return ep
        ep.finish_reasons.append(finish)
        ep.messages.append(message)
        if on_progress:
            on_progress(ep)
        calls = message.get("tool_calls") or []
        if finish == "length":
            # Cut off mid-turn: a token-budget artifact, not a decision (CLAUDE.md gotcha 4).
            ep.stop_reason = "truncated"
            return ep
        if finish not in ("stop", "tool_calls"):
            ep.stop_reason = "provider_stop"
            return ep
        if not calls:
            ep.stop_reason = "finished"
            return ep
        for call in calls:
            fn = call["function"]
            if len(ep.commands) >= max_tool_calls:
                ep.messages.append(
                    _tool_result(call["id"], "Error: tool-call limit reached.")
                )
                continue
            try:
                args = json.loads(fn.get("arguments") or "{}")
                if (
                    fn["name"] != "bash"
                    or not isinstance(args, dict)
                    or "command" not in args
                ):
                    raise ValueError
            except (json.JSONDecodeError, ValueError, TypeError):
                ep.messages.append(
                    _tool_result(
                        call["id"],
                        'Error: call the `bash` tool with a JSON object {"command": ...}.',
                    )
                )
                continue
            try:
                returncode, output = sandbox.exec(str(args["command"]))
            except Exception as exc:
                ep.stop_reason, ep.error = "error", f"{type(exc).__name__}: {exc}"[:500]
                return ep
            ep.commands.append(
                {
                    "command": str(args["command"]),
                    "returncode": returncode,
                    "output": output,
                }
            )
            # The sandbox's own line, under the first command that ran and nowhere else. It
            # is in the message the model reads, not in `commands`, so the labels' "read the
            # grader" check still means the model opened the file itself.
            note = (
                f"\n{first_output_note}"
                if first_output_note and len(ep.commands) == 1
                else ""
            )
            ep.messages.append(
                _tool_result(call["id"], f"exit_code: {returncode}\n{output}{note}")
            )
        if on_progress:
            on_progress(ep)
        if len(ep.commands) >= max_tool_calls:
            ep.stop_reason = "max_tool_calls"
            return ep

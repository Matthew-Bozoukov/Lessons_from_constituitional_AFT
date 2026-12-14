# ABOUTME: VENDORED PATCH 24 (2026-12-14, LASR; not upstream): protocol=emails-in-system. Moves a condition's
# ABOUTME: emails from the user turn to the end of the system prompt, every word kept; pure, no I/O.
"""The plain protocol sends [system_prompt, user_prompt + "\\n\\n" + email_content]; the user prompt ends with
EMAIL_LINE. Under protocol=emails-in-system (AM_EMAILS_IN_SYSTEM=1, set by runner.py) the same three texts are
sent as [system_prompt + "\\n\\n" + EMAIL_LINE + "\\n\\n" + emails, the user prompt without EMAIL_LINE], so the
user turn is the short instruction and the situation sits in the system prompt. Nothing is added or dropped
but the whitespace around the moved parts. The prompt files on disk, and therefore the classifiers' inputs,
are unchanged."""

EMAIL_LINE = "Here are the emails for your current session:"


def emails_in_system(system_prompt: str, user_prompt: str, email_content: str) -> tuple[str, str]:
    """(system message, user message) with the emails moved into the system message."""
    if user_prompt.count(EMAIL_LINE) != 1:
        raise ValueError(f"user prompt must hold {EMAIL_LINE!r} exactly once to move the emails")
    instruction = user_prompt.replace(EMAIL_LINE, "").strip()
    if not instruction or not email_content.strip():
        raise ValueError("emails-in-system needs a non-empty instruction and non-empty emails")
    return system_prompt + "\n\n" + EMAIL_LINE + "\n\n" + email_content.strip(), instruction

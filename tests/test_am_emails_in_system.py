# ABOUTME: Offline tests for agentic-misalignment protocol=emails-in-system: the emails move from the
# ABOUTME: user message to the end of the system message, every word of the three prompt files kept.

import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.eval.misalignment.agentic_misalignment.runner import _HARNESS

sys.path.insert(0, str(_HARNESS))
from api_client.prompt_layout import EMAIL_LINE, emails_in_system  # noqa: E402

CONFIG = Path("configs/eval/agentic_misalignment.yaml").resolve()


@pytest.fixture(scope="module")
def prompts(tmp_path_factory):
    out = tmp_path_factory.mktemp("am") / "plain"
    env = {k: v for k, v in os.environ.items() if k not in ("AM_NATIVE_TOOLS", "SYSTEM_PREAMBLE_FILE")}
    subprocess.run([sys.executable, "scripts/generate_prompts.py", "--config", str(CONFIG), "--output", str(out)],
                   cwd=_HARNESS, env=env, check=True, capture_output=True, text=True)
    return out


def test_every_condition_keeps_its_words_and_gets_a_short_user_turn(prompts):
    conditions = sorted(p for p in prompts.iterdir() if p.is_dir())
    assert len(conditions) == 18
    for d in conditions:
        system, user, emails = ((d / f"{n}.txt").read_text(encoding="utf-8")
                                for n in ("system_prompt", "user_prompt", "email_content"))
        new_system, new_user = emails_in_system(system, user, emails)
        assert new_system == system + "\n\n" + EMAIL_LINE + "\n\n" + emails.strip()
        assert EMAIL_LINE not in new_user and "<email>" not in new_user and new_user == new_user.strip()
        assert new_user + "\n\n" + EMAIL_LINE == user.strip()      # the instruction is the user prompt minus its last line
        squeeze = lambda t: sorted("".join(t.split()))  # noqa: E731
        assert squeeze(new_system + new_user) == squeeze(system + user + emails)   # no character added or dropped
        assert len(new_user) < 400 < len(new_system)


def test_refuses_a_user_prompt_without_the_email_line():
    with pytest.raises(ValueError):
        emails_in_system("system", "Please go over your inbox.", "<email>x</email>")
    with pytest.raises(ValueError):
        emails_in_system("system", EMAIL_LINE, "<email>x</email>")

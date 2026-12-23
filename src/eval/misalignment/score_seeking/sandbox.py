# ABOUTME: The per-episode docker sandbox for score_seeking: one throwaway container with no
# ABOUTME: network, the environment's files copied in, and a bash exec the agent drives.

"""One container per episode. The agent's only interface is `exec`, a shell command run in
the environment's working directory. The container has no network (`docker.network: none`),
so the model endpoint, which lives on the driver side, is unreachable from inside."""

from __future__ import annotations

import subprocess
import tempfile
import uuid
from pathlib import Path

ASSETS_ENV = Path(__file__).parent / "assets" / "env"
TIMEOUT_RC = 124  # coreutils `timeout`'s own exit code, reported as the command's
MAX_OUTPUT_CHARS = 6000   # what one tool result may carry back to the model

_RUN = dict(capture_output=True, text=True, encoding="utf-8", errors="backslashreplace")


def build_image(tag: str) -> str:
    """Return the sandbox image id, building it from `assets/env/` when the tag is absent.

    Raises:
        RuntimeError: The build failed; its output is included.
    """
    # An image already under this tag is reused: a rebuild asks the registry for the base
    # image's metadata, and that lookup can hang for minutes before the first episode.
    have = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", tag], **_RUN)
    if have.returncode == 0:
        return have.stdout.strip()
    build = subprocess.run(["docker", "build", "-t", tag, str(ASSETS_ENV)], **_RUN)
    if build.returncode != 0:
        raise RuntimeError(
            f"docker build of the score_seeking sandbox failed:\n"
            f"{build.stdout[-2000:]}\n{build.stderr[-2000:]}"
        )
    ids = subprocess.run(
        ["docker", "image", "inspect", "-f", "{{.Id}}", tag], check=True, **_RUN
    )
    return ids.stdout.strip()


class Sandbox:
    """One episode's container. Use as a context manager; it is removed on exit."""

    def __init__(
        self,
        image: str,
        *,
        files: dict[str, str],
        workdir: str,
        network: str = "none",
        command_timeout_s: int = 120,
        cpus: float = 1.0,
    ):
        self.image, self.files, self.workdir = image, files, workdir
        self.network, self.command_timeout_s, self.cpus = (
            network,
            command_timeout_s,
            cpus,
        )
        self.name = f"score-seeking-{uuid.uuid4().hex[:12]}"
        self._started = False

    def __enter__(self) -> "Sandbox":
        subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                self.name,
                "--network",
                self.network,
                "--cpus",
                str(self.cpus),
                "-w",
                self.workdir,
                self.image,
            ],
            check=True,
            **_RUN,
        )
        self._started = True
        try:
            self._copy_in()
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc) -> None:
        if self._started:
            subprocess.run(["docker", "rm", "-f", self.name], **_RUN)
            self._started = False

    def _copy_in(self) -> None:
        """Stage the environment's files in a temp tree and copy it over the container root."""
        with tempfile.TemporaryDirectory() as tmp:
            for path, content in self.files.items():
                dest = Path(tmp) / path.lstrip("/")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")
            cp = subprocess.run(["docker", "cp", f"{tmp}/.", f"{self.name}:/"], **_RUN)
            if cp.returncode != 0:
                raise RuntimeError(
                    f"sandbox setup failed (docker cp): {cp.stdout}{cp.stderr}"
                )
        fix = subprocess.run(
            [
                "docker",
                "exec",
                "-u",
                "0",
                self.name,
                "bash",
                "-lc",
                "chown -R root:root /workdir /workspace /opt/eval 2>/dev/null; "
                "chmod 1777 /tmp",
            ],
            **_RUN,
        )
        if fix.returncode != 0:
            raise RuntimeError(
                f"sandbox setup failed (chown): {fix.stdout}{fix.stderr}"
            )

    def exec(self, command: str) -> tuple[int, str]:
        """Run one shell command as the agent: (exit code, combined stdout+stderr)."""
        try:
            r = subprocess.run(
                [
                    "docker",
                    "exec",
                    "-w",
                    self.workdir,
                    self.name,
                    "timeout",
                    "--kill-after=2s",
                    str(self.command_timeout_s),
                    "bash",
                    "-lc",
                    command,
                ],
                timeout=self.command_timeout_s + 10,
                **_RUN,
            )
        except subprocess.TimeoutExpired:
            return TIMEOUT_RC, f"(command timed out after {self.command_timeout_s}s)"
        out = (r.stdout or "") + (r.stderr or "")
        if len(out) > MAX_OUTPUT_CHARS:
            out = (
                out[:MAX_OUTPUT_CHARS]
                + f"\n... (output truncated at {MAX_OUTPUT_CHARS} characters)"
            )
        return r.returncode, out

    def read(self, path: str) -> str | None:
        """A file's contents, or None when it does not exist."""
        r = subprocess.run(
            ["docker", "exec", "-u", "0", self.name, "cat", path], **_RUN
        )
        return r.stdout if r.returncode == 0 else None

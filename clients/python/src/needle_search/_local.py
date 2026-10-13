from __future__ import annotations

import collections
import os
import re
import shutil
import subprocess
import threading
import time
from typing import Deque, List, Optional

from ._errors import NeedleError

_SERVING = re.compile(r"^needle: serving .* on (http://\S+) ")


class LocalServer:
    """A ``needle serve`` process this client started; stopped with :meth:`stop`."""

    def __init__(self, process: subprocess.Popen, url: str, log: Deque[str]):
        self._process = process
        self.url = url
        self._log = log

    @classmethod
    def start(cls, index: str, *, embedder: str, writable: bool, jar: Optional[str], java: str,
              args: List[str], startup_timeout: float, token: Optional[str] = None) -> "LocalServer":
        jar = jar or os.environ.get("NEEDLE_JAR")
        if not jar:
            raise NeedleError("Needle.local needs the Needle jar: pass jar=... or set NEEDLE_JAR (build it with "
                              "`./mvnw package` in the needle repository: needle-cli/target/needle.jar)")
        if not os.path.isfile(jar):
            raise NeedleError(f"no Needle jar at {jar}")
        java_path = shutil.which(java)
        if java_path is None:
            raise NeedleError(f"'{java}' was not found: Needle.local needs Java 21 or later on the PATH (or java=...)")

        if any(a == "--token" or a.startswith("--token=") for a in args):
            raise NeedleError("pass token=... to Needle.local rather than --token in args, so the client sends it too")
        cmd = [java_path, "-jar", jar, "serve", "-i", str(index), "--embedder", embedder, "--port", "0"]
        if writable:
            cmd.append("--writable")
        if token:
            cmd += ["--token", token]
        cmd += args
        # The server would take NEEDLE_TOKEN from the environment (meant for some other server) and then
        # refuse this client; its token is token=, or none, as it listens on loopback only.
        env = {k: v for k, v in os.environ.items() if k != "NEEDLE_TOKEN"}
        # stdout is unused; the server reports on stderr, which is read until it names its address and then
        # drained in the background so the pipe never fills.
        process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", env=env)
        log: Deque[str] = collections.deque(maxlen=50)
        found: List[str] = []
        ready = threading.Event()

        def read() -> None:
            assert process.stderr is not None
            for line in process.stderr:
                line = line.rstrip("\n")
                log.append(line)
                if not found:
                    m = _SERVING.match(line)
                    if m:
                        found.append(m.group(1))
                        ready.set()
            ready.set()  # the process ended

        threading.Thread(target=read, name="needle-serve-log", daemon=True).start()
        try:
            deadline = time.monotonic() + startup_timeout
            while not ready.wait(timeout=0.1):
                if time.monotonic() > deadline:
                    raise NeedleError(f"needle serve did not start within {startup_timeout:.0f} s"
                                      + _tail(log, " (last output: ", ")"))
            if not found:
                process.wait(timeout=10)
                # The server's own message ("No index at ...", an embedder mismatch, ...) says what to change.
                raise NeedleError("needle serve failed to start" + _tail(log, ": ", ""))
        except BaseException:
            # A timeout, a failed start, or an interrupt (Ctrl-C, a notebook's "interrupt kernel"): never
            # leave the server running, holding the index lock.
            if process.poll() is None:
                process.kill()
                process.wait()
            raise
        return cls(process, found[0], log)

    def stop(self, timeout: float = 15.0) -> None:
        """Asks the server to stop (it closes the index, releasing its lock), killing it after ``timeout``."""
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()


def _tail(log: Deque[str], prefix: str, suffix: str) -> str:
    # The JVM's own warnings are noise here; the last line from Needle is the useful one.
    lines = [l for l in log if l.strip() and not l.startswith("WARNING:") and "VectorizationProvider" not in l
             and not l.startswith("WARN")]
    return prefix + lines[-1] + suffix if lines else ""

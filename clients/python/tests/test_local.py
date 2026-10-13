"""Needle.local's checks before it starts anything."""

import _thread
import os
import sys
import threading

import pytest

from needle_search import Needle, NeedleError


def test_a_missing_jar_says_how_to_get_one(monkeypatch):
    monkeypatch.delenv("NEEDLE_JAR", raising=False)
    with pytest.raises(NeedleError) as e:
        Needle.local("./index")
    assert "NEEDLE_JAR" in str(e.value) and "./mvnw package" in str(e.value)


def test_a_jar_path_that_does_not_exist_is_named(tmp_path):
    with pytest.raises(NeedleError) as e:
        Needle.local("./index", jar=str(tmp_path / "nope.jar"))
    assert "no Needle jar at" in str(e.value)


def test_missing_java_is_named(tmp_path):
    jar = tmp_path / "needle.jar"
    jar.write_bytes(b"")
    with pytest.raises(NeedleError) as e:
        Needle.local("./index", jar=str(jar), java="no-such-java-binary")
    assert "Java 21" in str(e.value)


def test_token_in_args_is_refused_in_favour_of_the_argument(tmp_path):
    jar = tmp_path / "needle.jar"
    jar.write_bytes(b"")
    with pytest.raises(NeedleError) as e:
        Needle.local("./index", jar=str(jar), args=["--token", "x"])
    assert "token=" in str(e.value)


@pytest.mark.skipif(sys.platform == "win32", reason="uses a shell script as a stand-in for java")
def test_an_interrupt_during_startup_kills_the_server(tmp_path):
    # A stand-in for java that never announces itself, as a server still loading a model would not.
    pid_file = tmp_path / "pid"
    fake_java = tmp_path / "java"
    fake_java.write_text(f"#!/bin/sh\necho $$ > {pid_file}\nexec sleep 60\n")
    fake_java.chmod(0o755)
    jar = tmp_path / "needle.jar"
    jar.write_bytes(b"")

    timer = threading.Timer(1.0, _thread.interrupt_main)   # Ctrl-C, or a notebook's "interrupt kernel"
    timer.start()
    with pytest.raises(KeyboardInterrupt):
        Needle.local("./index", jar=str(jar), java=str(fake_java), startup_timeout=30)
    timer.cancel()
    pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)   # gone, not orphaned

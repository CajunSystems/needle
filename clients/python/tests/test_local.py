"""Needle.local's checks before it starts anything."""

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

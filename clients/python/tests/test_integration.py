"""Against the real server: runs when NEEDLE_JAR points at a built needle.jar (CI builds one)."""

import os
import subprocess

import pytest

from needle_search import Needle, NeedleError

JAR = os.environ.get("NEEDLE_JAR")
pytestmark = pytest.mark.skipif(not JAR, reason="set NEEDLE_JAR to a built needle.jar to run")


@pytest.fixture
def index(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "install.md").write_text("# Install\n\nRun the installer script.\n\n## Upgrade\n\nRun self update.\n")
    (docs / "cache.md").write_text("# Cache\n\nClean it with cache clean.\n")
    idx = tmp_path / "idx"
    subprocess.run(["java", "-jar", JAR, "index", str(docs), "-i", str(idx), "--embedder", "none"],
                   check=True, capture_output=True)
    return idx


def test_search_read_and_health_on_a_local_server(index):
    with Needle.local(str(index), embedder="none") as needle:
        health = needle.health()
        assert (health.documents, health.writable, health.semantic) == (2, False, False)
        hits = needle.search("self update", mode="lexical", top_k=2, explain=True)
        assert hits.hits[0].document == "install.md" and hits.trace
        assert "Run self update." in needle.document("install.md").text
        assert sorted(needle.documents()) == ["cache.md", "install.md"]
        with pytest.raises(NeedleError) as e:
            needle.put("x.md", "x")
        assert e.value.status == 403 and "--writable" in str(e.value)
        server = needle._server._process
    assert server.poll() is not None, "closing the client stops the server"


def test_writes_on_a_writable_local_server(index):
    with Needle.local(str(index), embedder="none", writable=True) as needle:
        assert needle.put("notes/today.md", "# Today\n\nShip the python client.", metadata={"team": "docs"}) == 1
        hit = needle.search("python client", mode="lexical").hits[0]
        assert (hit.document, hit.metadata["team"]) == ("notes/today.md", "docs")
        needle.delete("notes/today.md")
        with pytest.raises(NeedleError) as e:
            needle.delete("notes/today.md")
        assert e.value.status == 404
    # The lock was released: the index opens for writing again.
    subprocess.run(["java", "-jar", JAR, "index", str(index.parent / "docs"), "-i", str(index), "--embedder", "none"],
                   check=True, capture_output=True)


def test_a_token_in_the_environment_does_not_lock_the_client_out(index, monkeypatch):
    monkeypatch.setenv("NEEDLE_TOKEN", "meant-for-another-server")
    with Needle.local(str(index), embedder="none") as needle:
        assert needle.health().documents == 2


def test_a_token_argument_protects_the_server_and_is_sent(index):
    with Needle.local(str(index), embedder="none", token="s3cret") as needle:
        assert needle.health().documents == 2
        with Needle(needle.url) as anonymous:
            with pytest.raises(NeedleError) as e:
                anonymous.health()
        assert e.value.status == 401


def test_a_server_that_cannot_start_reports_why(tmp_path):
    with pytest.raises(NeedleError) as e:
        Needle.local(str(tmp_path / "missing"), embedder="none")
    assert "No index at" in str(e.value)

"""The client against an in-process stand-in for the server: no Java, no network."""

import asyncio
import json

import httpx
import pytest

from needle_search import AsyncNeedle, Context, Needle, NeedleError

HIT = {"document": "guide/install.md", "chunk": "guide/install.md#0", "ordinal": 0, "score": 0.03,
       "text": "Install > Upgrade\n\nRun self update.", "metadata": {"format": "markdown"}}


def server(handler):
    requests = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    return httpx.MockTransport(record), requests


def test_search_sends_only_what_was_set_and_parses_hits():
    transport, requests = server(lambda r: httpx.Response(200, json={"hits": [HIT]}))
    with Needle(transport=transport) as needle:
        result = needle.search("self update", top_k=3, filters={"team": "docs"}, context=Context("section", max_chars=500))
    body = json.loads(requests[0].content)
    assert requests[0].method == "POST" and requests[0].url.path == "/v1/search"
    assert body == {"query": "self update", "top_k": 3, "filters": {"team": "docs"},
                    "context": {"mode": "section", "max_chars": 500}}
    assert len(result) == 1 and result.trace is None
    hit = next(iter(result))
    assert (hit.document, hit.metadata["format"], hit.context) == ("guide/install.md", "markdown", None)
    assert hit.content == hit.text, "without context, content is the chunk text"


def test_explain_and_context_come_back():
    reply = {"hits": [dict(HIT, context="more text", ranks={"lexical": 1})],
             "trace": [{"name": "lexical", "ms": 1.5, "results": 50}]}
    transport, requests = server(lambda r: httpx.Response(200, json=reply))
    with Needle(transport=transport) as needle:
        result = needle.search("x", context="neighbours", explain=True, depth="auto", rerank=False)
    assert json.loads(requests[0].content) == {"query": "x", "context": "neighbours", "explain": True,
                                               "depth": "auto", "rerank": False}
    assert result.hits[0].content == "more text" and result.hits[0].ranks == {"lexical": 1}
    assert result.trace[0].name == "lexical" and result.trace[0].results == 50


def test_documents_and_writes_use_the_id_query_parameter():
    def handle(r: httpx.Request) -> httpx.Response:
        if r.method == "GET" and r.url.path == "/v1/document":
            return httpx.Response(200, json={"id": r.url.params["id"], "text": "t", "chunks": 2, "metadata": {}})
        if r.method == "PUT":
            return httpx.Response(200, json={"id": r.url.params["id"], "chunks": 3})
        return httpx.Response(200, json={"id": r.url.params["id"], "deleted": True})

    transport, requests = server(handle)
    with Needle(transport=transport) as needle:
        assert needle.document("a b/c%.md").id == "a b/c%.md", "ids with spaces, slashes and % round-trip"
        assert needle.put("x.md", "# X", metadata={"k": "v"}, format="markdown") == 3
        needle.delete("x.md")
    assert json.loads(requests[1].content) == {"text": "# X", "metadata": {"k": "v"}, "format": "markdown"}
    assert [r.method for r in requests] == ["GET", "PUT", "DELETE"]


def test_server_errors_carry_status_and_message():
    transport, _ = server(lambda r: httpx.Response(400, json={"error": "depth deep: this server has no agent"}))
    with Needle(transport=transport) as needle:
        with pytest.raises(NeedleError) as e:
            needle.search("x", depth="deep")
    assert e.value.status == 400 and str(e.value) == "depth deep: this server has no agent"

    transport, _ = server(lambda r: httpx.Response(502, text="<html>Bad gateway</html>"))
    with Needle(transport=transport) as needle:
        with pytest.raises(NeedleError) as e:
            needle.health()
    assert e.value.status == 502 and "Bad gateway" in str(e.value), "a non-JSON error body is passed on"


def test_an_unreachable_server_says_how_to_start_one():
    def refuse(r):
        raise httpx.ConnectError("connection refused", request=r)

    transport, _ = server(refuse)
    with Needle("http://127.0.0.1:1", transport=transport) as needle:
        with pytest.raises(NeedleError) as e:
            needle.health()
    assert e.value.status is None and "needle serve" in str(e.value) and "127.0.0.1:1" in str(e.value)


def test_the_token_is_sent_as_a_bearer_header():
    transport, requests = server(lambda r: httpx.Response(200, json={"documents": []}))
    with Needle(token="s3cret", transport=transport) as needle:
        assert needle.documents() == []
    assert requests[0].headers["Authorization"] == "Bearer s3cret"


def test_async_client_mirrors_the_sync_one():
    async def run():
        async def handle(r):
            return httpx.Response(200, json={"hits": [HIT]})

        async with AsyncNeedle(transport=httpx.MockTransport(handle)) as needle:
            return await needle.search("self update")

    assert asyncio.run(run()).hits[0].document == "guide/install.md"

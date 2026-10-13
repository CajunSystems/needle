from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Union

import httpx

from ._errors import NeedleError
from ._models import Context, DocumentText, Health, SearchResult

DEFAULT_URL = "http://127.0.0.1:7700"

ContextArg = Union[None, str, Context]


def _search_body(query: str, top_k: Optional[int], mode: Optional[str], filters: Optional[Mapping[str, str]],
                 one_per_document: Optional[bool], follow_links: Optional[bool], context: ContextArg,
                 rerank: Optional[bool], rewrite: Optional[bool], depth: Optional[str],
                 explain: bool) -> Dict[str, Any]:
    # Only what the caller set is sent, so the server's documented defaults apply to the rest.
    body: Dict[str, Any] = {"query": query}
    for name, value in (("top_k", top_k), ("mode", mode), ("one_per_document", one_per_document),
                        ("follow_links", follow_links), ("rerank", rerank), ("rewrite", rewrite),
                        ("depth", depth)):
        if value is not None:
            body[name] = value
    if filters:
        body["filters"] = dict(filters)
    if context is not None:
        body["context"] = context._json() if isinstance(context, Context) else context
    if explain:
        body["explain"] = True
    return body


def _check(response: httpx.Response) -> Any:
    if response.is_success:
        return response.json()
    try:
        message = response.json().get("error") or response.text
    except ValueError:
        message = response.text or response.reason_phrase
    raise NeedleError(message, response.status_code)


def _unreachable(url: str, e: Exception) -> NeedleError:
    return NeedleError(f"cannot reach the Needle server at {url} ({e}); start one with "
                       f"`needle serve -i <index> --embedder <embedder>`, or use Needle.local(...)")


def _headers(token: Optional[str]) -> Dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


class Needle:
    """Client for a Needle server (``needle serve``). Thread-safe; close it, or use it as a context manager.

    >>> with Needle() as needle:                                  # http://127.0.0.1:7700
    ...     for hit in needle.search("pin the python version", top_k=3):
    ...         print(hit.document, hit.score)

    ``Needle.local("./index")`` starts a server from the Needle jar for you instead.
    """

    def __init__(self, url: str = DEFAULT_URL, *, token: Optional[str] = None, timeout: float = 60.0,
                 transport: Optional[httpx.BaseTransport] = None):
        self.url = url.rstrip("/")
        self._http = httpx.Client(base_url=self.url, headers=_headers(token), timeout=timeout, transport=transport)
        self._server = None  # a LocalServer this client started and stops on close

    @classmethod
    def local(cls, index: str, *, embedder: str = "onnx", writable: bool = False, jar: Optional[str] = None,
              java: str = "java", args: Optional[List[str]] = None, token: Optional[str] = None,
              startup_timeout: float = 120.0, timeout: float = 60.0) -> "Needle":
        """Starts ``needle serve`` for ``index`` on a free local port and returns a client for it.

        Needs Java 21+ and the Needle jar: pass ``jar=`` or set ``NEEDLE_JAR``. ``embedder`` must be the one
        the index was built with. ``args`` are extra ``needle serve`` flags, e.g. ``["--reranker", "onnx"]``.
        ``token`` requires it on the server and sends it from this client (``NEEDLE_TOKEN`` is not passed on).
        The server stops when the client is closed.
        """
        from ._local import LocalServer

        server = LocalServer.start(index, embedder=embedder, writable=writable, jar=jar, java=java,
                                   args=args or [], startup_timeout=startup_timeout, token=token)
        client = cls(server.url, token=token, timeout=timeout)
        client._server = server
        return client

    def _call(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            return _check(self._http.request(method, path, **kwargs))
        except httpx.TransportError as e:
            raise _unreachable(self.url, e) from e

    def health(self) -> Health:
        return Health._from(self._call("GET", "/v1/health"))

    def search(self, query: str, *, top_k: Optional[int] = None, mode: Optional[str] = None,
               filters: Optional[Mapping[str, str]] = None, one_per_document: Optional[bool] = None,
               follow_links: Optional[bool] = None, context: ContextArg = None, rerank: Optional[bool] = None,
               rewrite: Optional[bool] = None, depth: Optional[str] = None, explain: bool = False) -> SearchResult:
        """Searches the index. Unset arguments take the server's defaults (docs/api.md): 10 results, hybrid
        mode, one hit per document. ``depth="deep"`` or ``"auto"`` needs a server started with ``--deep``."""
        return SearchResult._from(self._call("POST", "/v1/search", json=_search_body(
            query, top_k, mode, filters, one_per_document, follow_links, context, rerank, rewrite, depth, explain)))

    def documents(self) -> List[str]:
        return self._call("GET", "/v1/documents")["documents"]

    def document(self, id: str) -> DocumentText:
        d = self._call("GET", "/v1/document", params={"id": id})
        return DocumentText(d["id"], d["text"], d["chunks"], dict(d.get("metadata") or {}))

    def put(self, id: str, text: str, *, metadata: Optional[Mapping[str, str]] = None,
            format: Optional[str] = None) -> int:
        """Adds or replaces a document (writable servers); returns its number of chunks. ``format`` is
        ``markdown``, ``html`` or ``text``, by default from the id's extension."""
        body: Dict[str, Any] = {"text": text}
        if metadata:
            body["metadata"] = dict(metadata)
        if format is not None:
            body["format"] = format
        return self._call("PUT", "/v1/document", params={"id": id}, json=body)["chunks"]

    def delete(self, id: str) -> None:
        """Removes a document (writable servers); a missing one is a NeedleError with status 404."""
        self._call("DELETE", "/v1/document", params={"id": id})

    def close(self) -> None:
        self._http.close()
        if self._server is not None:
            self._server.stop()
            self._server = None

    def __enter__(self) -> "Needle":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class AsyncNeedle:
    """The asyncio client: the same methods as :class:`Needle`, awaited.

    >>> async with AsyncNeedle() as needle:
    ...     result = await needle.search("pin the python version")
    """

    def __init__(self, url: str = DEFAULT_URL, *, token: Optional[str] = None, timeout: float = 60.0,
                 transport: Optional[httpx.AsyncBaseTransport] = None):
        self.url = url.rstrip("/")
        self._http = httpx.AsyncClient(base_url=self.url, headers=_headers(token), timeout=timeout,
                                       transport=transport)

    async def _call(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            return _check(await self._http.request(method, path, **kwargs))
        except httpx.TransportError as e:
            raise _unreachable(self.url, e) from e

    async def health(self) -> Health:
        return Health._from(await self._call("GET", "/v1/health"))

    async def search(self, query: str, *, top_k: Optional[int] = None, mode: Optional[str] = None,
                     filters: Optional[Mapping[str, str]] = None, one_per_document: Optional[bool] = None,
                     follow_links: Optional[bool] = None, context: ContextArg = None, rerank: Optional[bool] = None,
                     rewrite: Optional[bool] = None, depth: Optional[str] = None,
                     explain: bool = False) -> SearchResult:
        return SearchResult._from(await self._call("POST", "/v1/search", json=_search_body(
            query, top_k, mode, filters, one_per_document, follow_links, context, rerank, rewrite, depth, explain)))

    async def documents(self) -> List[str]:
        return (await self._call("GET", "/v1/documents"))["documents"]

    async def document(self, id: str) -> DocumentText:
        d = await self._call("GET", "/v1/document", params={"id": id})
        return DocumentText(d["id"], d["text"], d["chunks"], dict(d.get("metadata") or {}))

    async def put(self, id: str, text: str, *, metadata: Optional[Mapping[str, str]] = None,
                  format: Optional[str] = None) -> int:
        body: Dict[str, Any] = {"text": text}
        if metadata:
            body["metadata"] = dict(metadata)
        if format is not None:
            body["format"] = format
        return (await self._call("PUT", "/v1/document", params={"id": id}, json=body))["chunks"]

    async def delete(self, id: str) -> None:
        await self._call("DELETE", "/v1/document", params={"id": id})

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> "AsyncNeedle":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

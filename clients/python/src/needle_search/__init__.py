"""Python client for Needle: hybrid (BM25 + vector) search, served by ``needle serve``.

>>> from needle_search import Needle
>>> with Needle.local("./my-index") as needle:
...     for hit in needle.search("pin the python version", top_k=3):
...         print(hit.document, hit.content[:80])
"""

from ._client import AsyncNeedle, Needle
from ._errors import NeedleError
from ._models import Context, DocumentText, Health, Hit, SearchResult, Stage

__all__ = ["Needle", "AsyncNeedle", "NeedleError", "Context", "DocumentText", "Health", "Hit", "SearchResult",
           "Stage"]
__version__ = "0.1.0"

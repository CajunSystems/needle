from __future__ import annotations


class NeedleError(Exception):
    """A request the server refused, or that never reached it.

    ``status`` is the HTTP status (``None`` when the server could not be reached); ``str(error)`` is the
    server's message, which says what to change.
    """

    def __init__(self, message: str, status: "int | None" = None):
        super().__init__(message)
        self.status = status
        self.message = message

"""Shared error types for the pipeline."""


class UserError(Exception):
    """An expected, user-facing problem.

    The CLI prints only the message (no stack trace) when this is raised.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message

from __future__ import annotations

from dataclasses import dataclass, field


class IngestionError(Exception):
    """Base for ingestion failures; `user_message` is safe to show."""
    stage = "ingest"

    def __init__(self, user_message: str):
        super().__init__(user_message)
        self.user_message = user_message


class ValidationError(IngestionError):
    stage = "validate"


class UnsupportedFormat(IngestionError):
    stage = "identify"


class ParseError(IngestionError):
    stage = "parse"


@dataclass(frozen=True)
class Section:
    text: str
    location: dict = field(default_factory=dict)  # e.g. {"page": 3} or {"section": "Intro"}


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    location: dict

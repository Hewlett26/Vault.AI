"""Language-model provider interface. Adapters live beside this file."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator, Sequence


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    usage: Usage | None = None


@dataclass(frozen=True)
class ModelCapabilities:
    """None means 'unknown', never 'assumed supported'."""
    text: bool = True
    streaming: bool | None = None
    tool_calling: bool | None = None
    structured_output: bool | None = None
    vision: bool | None = None
    context_window: int | None = None


@dataclass(frozen=True)
class ModelInfo:
    id: str
    context_window: int | None = None
    owned_by: str | None = None
    kind: str = "chat"  # chat | audio | safety | embedding | inactive. Only "chat" models can power a specialist.


class ProviderError(Exception):
    code = "provider_error"
    http_status = 502

    def __init__(self, user_message: str, *, retry_after: float | None = None):
        super().__init__(user_message)
        self.user_message = user_message
        self.retry_after = retry_after


class ProviderNotConfigured(ProviderError):
    code, http_status = "provider_not_configured", 503


class ProviderAuthError(ProviderError):
    code, http_status = "provider_auth_failed", 502


class ProviderRateLimited(ProviderError):
    code, http_status = "provider_rate_limited", 429


class ProviderUnavailable(ProviderError):
    code, http_status = "provider_unavailable", 503


class ProviderTimeout(ProviderError):
    code, http_status = "provider_timeout", 504


class ProviderModelUnavailable(ProviderError):
    code, http_status = "model_unavailable", 400


class ProviderBadRequest(ProviderError):
    code, http_status = "provider_bad_request", 400


class ProviderBadResponse(ProviderError):
    code, http_status = "provider_bad_response", 502


class LLMProvider(ABC):
    id: str

    @abstractmethod
    async def list_models(self) -> list[ModelInfo]: ...

    @abstractmethod
    def capabilities(self, model: ModelInfo | None) -> ModelCapabilities: ...

    @abstractmethod
    async def generate(self, model: str, messages: Sequence[ChatMessage], *,
                       temperature: float = 0.2, max_tokens: int | None = None) -> Completion: ...

    @abstractmethod
    def stream(self, model: str, messages: Sequence[ChatMessage], *,
               temperature: float = 0.2, max_tokens: int | None = None) -> AsyncIterator[str]: ...

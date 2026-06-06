"""
Grammar-constrained structured output helpers for LLM providers.

This module adds an opt-in structured-output path for OpenAI-compatible LLM
clients without changing existing unstructured generation behavior.

Features:
- Lazy Instructor integration when the optional package is installed.
- Pydantic response-model validation for generated JSON.
- Retry prompts with validation feedback.
- JSON extraction and repair fallback for malformed provider output.
- Partial streaming deserialization from accumulated JSON chunks.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
from collections.abc import AsyncIterator
from importlib import import_module
from typing import Any, cast

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

class StructuredOutputError(ValueError):
    """Raised when structured output cannot be validated after retries."""


class StructuredOutputMixin:
    """Mixin that validates LLM responses against Pydantic models.

    Subclasses may override ``_call_structured_output_llm`` or
    ``_stream_structured_output_llm`` for provider-specific behavior. The
    default implementation targets existing OpenAI-compatible client patterns
    used in this repository: ``self.client.chat.completions.create`` or
    ``self._client.chat.completions.create``.
    """

    async def generate_structured[ResponseModelT: BaseModel](
        self,
        prompt: str,
        response_model: type[ResponseModelT],
        max_retries: int = 3,
    ) -> ResponseModelT:
        """Generate and validate a structured LLM response.

        Args:
            prompt: User prompt to send to the LLM.
            response_model: Pydantic model class used for validation.
            max_retries: Maximum validation attempts before failing.

        Returns:
            A validated Pydantic model instance.

        Raises:
            StructuredOutputError: If all attempts fail validation or parsing.
            ValueError: If ``max_retries`` is less than one.
        """

        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")

        instructor_result = await self._try_generate_with_instructor(prompt, response_model)
        if instructor_result is not None:
            return instructor_result

        last_error: Exception | None = None
        validation_feedback: str | None = None
        for attempt in range(1, max_retries + 1):
            output_prompt = _build_retry_prompt(prompt, response_model, validation_feedback, attempt)
            try:
                content = await self._call_structured_output_llm(
                    output_prompt,
                    response_model=response_model,
                    attempt=attempt,
                    previous_error=validation_feedback,
                )
                return validate_structured_output(content, response_model)
            except Exception as exc:
                last_error = exc
                validation_feedback = str(exc)
                logger.debug(
                    "Structured output validation failed on attempt %s/%s: %s",
                    attempt,
                    max_retries,
                    exc,
                )

        model_name = response_model.__name__
        raise StructuredOutputError(
            f"Failed to generate valid {model_name} after {max_retries} attempts: {last_error}"
        ) from last_error

    async def generate_partial[ResponseModelT: BaseModel](
        self,
        prompt: str,
        response_model: type[ResponseModelT],
    ) -> AsyncIterator[ResponseModelT]:
        """Stream partial structured responses as soon as they validate.

        Args:
            prompt: User prompt to send to the LLM.
            response_model: Pydantic model class used for validation.

        Yields:
            Validated Pydantic model instances from accumulated stream chunks.

        Raises:
            StructuredOutputError: If the stream completes without any valid
                structured object.
        """

        yielded_payloads: set[str] = set()
        buffer = ""
        async for chunk in self._stream_structured_output_llm(prompt, response_model=response_model):
            buffer += chunk
            parsed = _try_validate_structured_output(buffer, response_model)
            if parsed is None:
                continue
            payload = parsed.model_dump_json()
            if payload in yielded_payloads:
                continue
            yielded_payloads.add(payload)
            yield parsed

        if yielded_payloads:
            return

        parsed = _try_validate_structured_output(buffer, response_model)
        if parsed is not None:
            yield parsed
            return

        raise StructuredOutputError(
            f"Failed to deserialize partial {response_model.__name__} output from stream"
        )

    async def _try_generate_with_instructor[ResponseModelT: BaseModel](
        self,
        prompt: str,
        response_model: type[ResponseModelT],
    ) -> ResponseModelT | None:
        instructor_client = _build_instructor_client(self)
        if instructor_client is None:
            return None

        model = _resolve_model_name(self)
        create_kwargs: dict[str, Any] = {
            "model": model,
            "response_model": response_model,
            "messages": _structured_messages(prompt, response_model),
        }
        completion = instructor_client.chat.completions.create(**create_kwargs)
        if inspect.isawaitable(completion):
            completion = await completion
        if isinstance(completion, response_model):
            return completion
        return response_model.model_validate(completion)

    async def _call_structured_output_llm(
        self,
        prompt: str,
        *,
        response_model: type[BaseModel],
        attempt: int,
        previous_error: str | None,
    ) -> str:
        client = _resolve_openai_compatible_client(self)
        model = _resolve_model_name(self)
        request_kwargs: dict[str, Any] = {
            "model": model,
            "messages": _structured_messages(prompt, response_model),
            "response_format": {"type": "json_object"},
        }
        if attempt > 1 and previous_error:
            request_kwargs["metadata"] = {"structured_output_retry": str(attempt)}

        response = client.chat.completions.create(**request_kwargs)
        if inspect.isawaitable(response):
            response = await response
        return _extract_chat_content(response)

    async def _stream_structured_output_llm(
        self,
        prompt: str,
        *,
        response_model: type[BaseModel],
    ) -> AsyncIterator[str]:
        content = await self._call_structured_output_llm(
            prompt,
            response_model=response_model,
            attempt=1,
            previous_error=None,
        )
        yield content


def validate_structured_output[ResponseModelT: BaseModel](
    content: str,
    response_model: type[ResponseModelT],
) -> ResponseModelT:
    """Validate LLM text against a Pydantic response model.

    Args:
        content: Raw LLM text, ideally JSON but possibly fenced or malformed.
        response_model: Pydantic model class used for validation.

    Returns:
        A validated Pydantic model instance.

    Raises:
        StructuredOutputError: If JSON extraction/repair or model validation fails.
    """

    repaired = repair_json_output(content)
    try:
        return response_model.model_validate_json(repaired)
    except ValidationError as exc:
        raise StructuredOutputError(
            f"Response did not match {response_model.__name__}: {exc}"
        ) from exc


def repair_json_output(content: str) -> str:
    """Extract and repair JSON text from malformed LLM output.

    Args:
        content: Raw LLM output.

    Returns:
        JSON text suitable for Pydantic validation.

    Raises:
        StructuredOutputError: If no JSON object can be repaired.
    """

    candidates = _json_candidates(content)
    for candidate in candidates:
        for repaired in _repair_candidates(candidate):
            try:
                parsed = json.loads(repaired)
            except json.JSONDecodeError:
                continue
            return json.dumps(parsed, ensure_ascii=False)
    raise StructuredOutputError("LLM output did not contain repairable JSON")


def _try_validate_structured_output[ResponseModelT: BaseModel](
    content: str,
    response_model: type[ResponseModelT],
) -> ResponseModelT | None:
    try:
        return validate_structured_output(content, response_model)
    except StructuredOutputError:
        return None


def _build_retry_prompt(
    prompt: str,
    response_model: type[BaseModel],
    validation_feedback: str | None,
    attempt: int,
) -> str:
    schema_json = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
    if attempt == 1 or validation_feedback is None:
        return (
            f"{prompt}\n\nReturn only valid JSON that conforms to this schema:\n{schema_json}"
        )
    return (
        f"{prompt}\n\nYour previous response failed validation: {validation_feedback}\n"
        f"Return only corrected JSON that conforms to this schema:\n{schema_json}"
    )


def _structured_messages(prompt: str, response_model: type[BaseModel]) -> list[dict[str, str]]:
    schema_json = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
    return [
        {
            "role": "system",
            "content": "Return only valid JSON that matches the provided Pydantic schema.",
        },
        {
            "role": "user",
            "content": f"{prompt}\n\nPydantic JSON schema:\n{schema_json}",
        },
    ]


def _json_candidates(content: str) -> list[str]:
    stripped = content.strip()
    candidates: list[str] = []
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", stripped, re.DOTALL | re.IGNORECASE)
    if fence_match:
        candidates.append(fence_match.group(1).strip())
    object_match = re.search(r"\{.*\}", stripped, re.DOTALL)
    if object_match:
        candidates.append(object_match.group(0).strip())
    candidates.append(stripped)
    return list(dict.fromkeys(candidate for candidate in candidates if candidate))


def _repair_candidates(candidate: str) -> list[str]:
    normalized = candidate.strip()
    if normalized.startswith("{") and normalized.count("{") > normalized.count("}"):
        normalized = f"{normalized}{'}' * (normalized.count('{') - normalized.count('}'))}"
    if normalized.endswith(","):
        normalized = normalized[:-1]
    repaired = normalized
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
    repaired = re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_\-]*)(\s*:)", r'\1"\2"\3', repaired)
    repaired = _replace_single_quoted_strings(repaired)
    return list(dict.fromkeys([normalized, repaired]))


def _replace_single_quoted_strings(content: str) -> str:
    return re.sub(r"'([^'\\]*(?:\\.[^'\\]*)*)'", r'"\1"', content)


def _build_instructor_client(instance: object) -> Any | None:
    try:
        instructor = import_module("instructor")
    except ImportError:
        return None

    client = _resolve_optional_openai_client(instance)
    if client is None:
        return None
    from_openai = getattr(instructor, "from_openai", None)
    if from_openai is None:
        return None
    try:
        return from_openai(client)
    except Exception as exc:
        logger.debug("Instructor client setup failed; using JSON fallback: %s", exc)
        return None


def _resolve_openai_compatible_client(instance: object) -> Any:
    client = _resolve_optional_openai_client(instance)
    if client is None:
        raise StructuredOutputError(
            "Structured output requires an OpenAI-compatible client or an overridden "
            "_call_structured_output_llm method"
        )
    return client


def _resolve_optional_openai_client(instance: object) -> Any | None:
    for attribute in ("client", "_client"):
        client = getattr(instance, attribute, None)
        if client is not None and hasattr(client, "chat"):
            return client
    return None


def _resolve_model_name(instance: object) -> str:
    direct_model = getattr(instance, "model", None)
    if isinstance(direct_model, str) and direct_model:
        return direct_model
    for config_attribute in ("hyde_config", "expansion_config", "config"):
        config = getattr(instance, config_attribute, None)
        if config is None:
            continue
        for model_attribute in (
            "model",
            "openai_model",
            "rag_query_planner_model",
            "rag_ner_model",
        ):
            model = getattr(config, model_attribute, None)
            if isinstance(model, str) and model:
                return model
    return "Qwen3.5-4B-Q4_K_M.gguf"


def _extract_chat_content(response: Any) -> str:
    choices = getattr(response, "choices", None)
    if choices:
        first_choice = choices[0]
        message = getattr(first_choice, "message", None)
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content
    if isinstance(response, dict):
        return cast(str, response["choices"][0]["message"]["content"])
    raise StructuredOutputError("OpenAI-compatible response did not include message content")

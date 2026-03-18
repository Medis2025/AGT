#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.llm.gene_llm_adapter

GeneLLMAdapter
==============

职责
----
1. 作为 gene_data branch 的统一 LLM 适配层
2. 基于 AGT.shared.llm 的实际实现做统一封装
3. 提供统一的：
   - text generation
   - json generation
   - structured generation
4. 统一处理：
   - config 加载
   - PromptRunner 调用
   - JSON 解析
   - required_keys 校验
   - response formatting
   - error wrapping

依赖
----
- AGT.shared.llm.client.LLMClient
- AGT.shared.llm.prompt_runner.PromptRunner
- AGT.shared.llm.parser.parse_json
- AGT.shared.llm.response_formatter.*

设计原则
--------
- adapter 不内置业务 prompt
- adapter 不做 gene-specific query 语义逻辑
- adapter 只负责：
    prompt in -> llm response out
- prompt 由 prompts/ 和 nodes/ 层构造
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Generator, Iterable, List, Optional, Sequence

# 兼容单文件直接运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from AGT.shared.errors import LLMError, ParseError
from AGT.shared.llm.client import LLMClient
from AGT.shared.llm.parser import parse_json
from AGT.shared.llm.prompt_runner import PromptRunner
from AGT.shared.llm.response_formatter import (
    format_llm_error_result,
    format_llm_json_result,
    format_llm_text_result,
)


class GeneLLMAdapterError(Exception):
    """Base exception for GeneLLMAdapter."""


class GeneLLMInvokeError(GeneLLMAdapterError):
    """Raised when LLM invocation fails."""


class GeneLLMParseError(GeneLLMAdapterError):
    """Raised when response parsing fails."""


class GeneLLMAdapter:
    """
    GeneData branch unified adapter over AGT.shared.llm.

    推荐使用
    --------
    adapter = GeneLLMAdapter(config=llm_config, debug=True)

    text = adapter.generate_text(
        system_prompt="You are a biomedical assistant.",
        user_prompt="Explain TP53 in one short sentence."
    )

    obj = adapter.generate_json(
        system_prompt="Return ONLY JSON.",
        user_prompt='Return {"gene":"TP53","intent":"gene_summary","confidence":0.98}',
        required_keys=["gene", "intent", "confidence"]
    )
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        debug: bool = False,
    ) -> None:
        self.config: Dict[str, Any] = config or {}
        self.debug = debug

        self.client = self._build_client(self.config)
        self.runner = PromptRunner(self.client)

        self.model = getattr(self.client, "model", "unknown")
        self.temperature = getattr(self.client, "temperature", None)
        self.max_tokens = getattr(self.client, "max_tokens", None)
        self.timeout = getattr(self.client, "timeout", None)
        self.max_retries = getattr(self.client, "max_retries", None)

        if self.debug:
            self._log(
                "Initialized GeneLLMAdapter",
                extra={
                    "model": self.model,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                    "timeout": self.timeout,
                    "max_retries": self.max_retries,
                },
            )

    # ------------------------------------------------------------------
    # Public APIs
    # ------------------------------------------------------------------
    def ping(self) -> Dict[str, Any]:
        """Return adapter status for smoke test."""
        return {
            "ok": True,
            "adapter": self.__class__.__name__,
            "client_class": self.client.__class__.__name__,
            "runner_class": self.runner.__class__.__name__,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
        }

    def generate_text(
        self,
        *,
        system_prompt: Any,
        user_prompt: Any,
        format_result: bool = False,
    ) -> Any:
        """
        Generate plain text via PromptRunner.run_text().

        Returns
        -------
        str | Dict[str, Any]
            raw text by default; formatted dict if format_result=True
        """
        try:
            text = self.runner.run_text(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            text = self._normalize_text(text)

            if not text:
                raise GeneLLMInvokeError("LLM returned empty text response.")

            if self.debug:
                self._log(
                    "generate_text success",
                    extra={
                        "system_preview": self._preview(system_prompt),
                        "user_preview": self._preview(user_prompt),
                        "response_preview": text[:300],
                    },
                )

            if format_result:
                return format_llm_text_result(
                    text=text,
                    model=self.model,
                )
            return text

        except Exception as exc:
            if self.debug:
                self._log_exception("generate_text failed", exc)

            if format_result:
                return format_llm_error_result(
                    error_message=str(exc),
                    extra={
                        "stage": "generate_text",
                        "model": self.model,
                    },
                )
            raise GeneLLMInvokeError(str(exc)) from exc

    def generate_stream(
        self,
        *,
        system_prompt: Any,
        user_prompt: Any,
    ) -> Generator[str, None, None]:
        """
        Generate stream via PromptRunner.run_stream().
        """
        try:
            yield from self.runner.run_stream(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
        except Exception as exc:
            if self.debug:
                self._log_exception("generate_stream failed", exc)
            raise GeneLLMInvokeError(str(exc)) from exc

    def generate_json(
        self,
        *,
        system_prompt: Any,
        user_prompt: Any,
        required_keys: Optional[Iterable[str]] = None,
        format_result: bool = False,
    ) -> Any:
        """
        Generate JSON object.

        Strategy
        --------
        1. Use PromptRunner.run_json() with shared parse_json
        2. Validate dict output
        3. Validate required_keys
        """
        try:
            result = self.runner.run_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                parser=parse_json,
            )

            if not isinstance(result, dict):
                raise GeneLLMParseError(
                    f"Expected parsed JSON object(dict), got: {type(result).__name__}"
                )

            if required_keys:
                self._validate_required_keys(result, required_keys)

            if self.debug:
                self._log(
                    "generate_json success",
                    extra={
                        "required_keys": list(required_keys or []),
                        "parsed_keys": list(result.keys()),
                    },
                )

            if format_result:
                return format_llm_json_result(
                    data=result,
                    model=self.model,
                )
            return result

        except Exception as exc:
            if self.debug:
                self._log_exception("generate_json failed", exc)

            if format_result:
                return format_llm_error_result(
                    error_message=str(exc),
                    extra={
                        "stage": "generate_json",
                        "model": self.model,
                    },
                )
            raise GeneLLMParseError(str(exc)) from exc

    def generate_structured(
        self,
        *,
        system_prompt: Any,
        user_prompt: Any,
        required_keys: Optional[Iterable[str]] = None,
        output_schema: Optional[Any] = None,
        format_result: bool = False,
    ) -> Any:
        """
        Generate structured dict with optional light schema validation.
        """
        obj = self.generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            required_keys=required_keys,
            format_result=False,
        )

        if output_schema is not None:
            self._light_schema_check(obj, output_schema)

        if format_result:
            return format_llm_json_result(
                data=obj,
                model=self.model,
            )
        return obj

    def run_messages_text(
        self,
        *,
        messages: List[Dict[str, Any]],
        format_result: bool = False,
    ) -> Any:
        """
        Directly use underlying LLMClient.chat_messages_text().
        """
        try:
            text = self.client.chat_messages_text(messages=messages)
            text = self._normalize_text(text)

            if format_result:
                return format_llm_text_result(
                    text=text,
                    model=self.model,
                )
            return text

        except Exception as exc:
            if self.debug:
                self._log_exception("run_messages_text failed", exc)

            if format_result:
                return format_llm_error_result(
                    error_message=str(exc),
                    extra={
                        "stage": "run_messages_text",
                        "model": self.model,
                    },
                )
            raise GeneLLMInvokeError(str(exc)) from exc

    def run_messages_json(
        self,
        *,
        messages: List[Dict[str, Any]],
        required_keys: Optional[Iterable[str]] = None,
        format_result: bool = False,
    ) -> Any:
        """
        Directly use underlying LLMClient.chat_messages_text() + parse_json().
        """
        try:
            text = self.client.chat_messages_text(messages=messages)
            obj = parse_json(text)

            if not isinstance(obj, dict):
                raise GeneLLMParseError(
                    f"Expected parsed JSON object(dict), got: {type(obj).__name__}"
                )

            if required_keys:
                self._validate_required_keys(obj, required_keys)

            if format_result:
                return format_llm_json_result(
                    data=obj,
                    model=self.model,
                )
            return obj

        except Exception as exc:
            if self.debug:
                self._log_exception("run_messages_json failed", exc)

            if format_result:
                return format_llm_error_result(
                    error_message=str(exc),
                    extra={
                        "stage": "run_messages_json",
                        "model": self.model,
                    },
                )
            raise GeneLLMParseError(str(exc)) from exc

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _build_client(self, config: Dict[str, Any]) -> LLMClient:
        """
        Build shared LLMClient from config.

        Compatible with:
        1. direct llm config
        2. whole project config containing 'llm'
        3. empty config -> LLMClient()
        """
        try:
            if not config:
                return LLMClient()

            # 优先走官方 from_config
            return LLMClient.from_config(config)

        except Exception as exc:
            if self.debug:
                self._log_exception("LLMClient.from_config failed, fallback to default", exc)

            try:
                return LLMClient()
            except Exception as inner_exc:
                raise GeneLLMInvokeError(
                    f"Failed to initialize LLMClient: {inner_exc}"
                ) from inner_exc

    def _validate_required_keys(
        self,
        obj: Dict[str, Any],
        required_keys: Iterable[str],
    ) -> None:
        missing = [k for k in required_keys if k not in obj]
        if missing:
            raise GeneLLMParseError(f"Missing required keys: {missing}")

    def _light_schema_check(self, obj: Dict[str, Any], output_schema: Any) -> None:
        """
        Light schema validation only.
        """
        try:
            if callable(output_schema):
                output_schema(**obj)
        except TypeError:
            # 只做轻量检查，不阻断主流程
            if self.debug:
                self._log(
                    "light schema check skipped due to signature mismatch",
                    extra={"schema": str(output_schema)},
                )
        except Exception as exc:
            if self.debug:
                self._log_exception("light schema check failed", exc)

    def _normalize_text(self, text: str) -> str:
        if not isinstance(text, str):
            return str(text)
        return text.strip().replace("\r\n", "\n").replace("\r", "\n")

    def _preview(self, content: Any, limit: int = 160) -> str:
        try:
            if isinstance(content, str):
                text = content
            else:
                text = json.dumps(content, ensure_ascii=False)
        except Exception:
            text = str(content)
        return text[:limit]

    def _log(self, msg: str, extra: Optional[Dict[str, Any]] = None) -> None:
        if extra:
            print(f"[GeneLLMAdapter][INFO] {msg} | {json.dumps(extra, ensure_ascii=False)}")
        else:
            print(f"[GeneLLMAdapter][INFO] {msg}")

    def _log_exception(self, msg: str, exc: Exception) -> None:
        print(f"[GeneLLMAdapter][ERROR] {msg}: {exc}")
        print(traceback.format_exc())


# ----------------------------------------------------------------------
# Local smoke test using ACTUAL shared.llm modules
# ----------------------------------------------------------------------
def _demo_ping() -> None:
    print("=" * 80)
    print("GeneLLMAdapter ping")
    print("=" * 80)

    adapter = GeneLLMAdapter(config={}, debug=True)
    print(json.dumps(adapter.ping(), ensure_ascii=False, indent=2))


def _demo_generate_text(adapter: GeneLLMAdapter) -> None:
    print("\n" + "=" * 80)
    print("Demo 1: generate_text")
    print("=" * 80)

    result = adapter.generate_text(
        system_prompt="You are a concise biomedical assistant.",
        user_prompt="Introduce TP53 in one short sentence.",
        format_result=False,
    )
    print(result)


def _demo_generate_json(adapter: GeneLLMAdapter) -> None:
    print("\n" + "=" * 80)
    print("Demo 2: generate_json")
    print("=" * 80)

    system_prompt = (
        "You are a biomedical query parser. "
        "Return ONLY valid JSON with keys: "
        'intent, gene, confidence.'
    )
    user_prompt = (
        'Parse this query: "What diseases are associated with TP53?" '
        'Return JSON only like: '
        '{"intent":"gene_associated_diseases","gene":"TP53","confidence":0.98}'
    )

    result = adapter.generate_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        required_keys=["intent", "gene", "confidence"],
        format_result=False,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _demo_messages_text(adapter: GeneLLMAdapter) -> None:
    print("\n" + "=" * 80)
    print("Demo 3: run_messages_text")
    print("=" * 80)

    messages = [
        {"role": "system", "content": "You are a concise biomedical assistant."},
        {"role": "user", "content": "Briefly explain EGFR in 2 short sentences."},
    ]

    result = adapter.run_messages_text(
        messages=messages,
        format_result=False,
    )
    print(result)


def _demo_messages_json(adapter: GeneLLMAdapter) -> None:
    print("\n" + "=" * 80)
    print("Demo 4: run_messages_json")
    print("=" * 80)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a biomedical query parser. "
                "Return ONLY valid JSON with keys: intent, gene, confidence."
            ),
        },
        {
            "role": "user",
            "content": (
                'Parse: "Where is BRCA1 located?" '
                'Return JSON only like '
                '{"intent":"gene_position","gene":"BRCA1","confidence":0.95}'
            ),
        },
    ]

    result = adapter.run_messages_json(
        messages=messages,
        required_keys=["intent", "gene", "confidence"],
        format_result=False,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _demo_stream(adapter: GeneLLMAdapter) -> None:
    print("\n" + "=" * 80)
    print("Demo 5: generate_stream")
    print("=" * 80)

    pieces: List[str] = []
    for chunk in adapter.generate_stream(
        system_prompt="You are a concise biomedical assistant.",
        user_prompt="Please introduce BRCA2 in 3 short sentences.",
    ):
        print(chunk, end="", flush=True)
        pieces.append(chunk)

    print("\n")
    print("--- merged stream result ---")
    print("".join(pieces))


if __name__ == "__main__":
    print("=== GeneLLMAdapter Demo (actual AGT.shared.llm) ===")

    try:
        _demo_ping()

        adapter = GeneLLMAdapter(config={}, debug=True)

        print("\n[INFO] Starting real smoke tests with shared.llm modules...")
        print("[INFO] This requires a valid API key environment, e.g. DEEPSEEK_API_KEY\n")

        try:
            _demo_generate_text(adapter)
        except Exception as e:
            print(f"[WARN] Demo 1 generate_text failed: {e}")

        try:
            _demo_generate_json(adapter)
        except Exception as e:
            print(f"[WARN] Demo 2 generate_json failed: {e}")

        try:
            _demo_messages_text(adapter)
        except Exception as e:
            print(f"[WARN] Demo 3 run_messages_text failed: {e}")

        try:
            _demo_messages_json(adapter)
        except Exception as e:
            print(f"[WARN] Demo 4 run_messages_json failed: {e}")

        try:
            _demo_stream(adapter)
        except Exception as e:
            print(f"[WARN] Demo 5 generate_stream failed: {e}")

        print("\n" + "=" * 80)
        print("DONE")
        print("=" * 80)
        print(
            "GeneLLMAdapter smoke test finished.\n"
            "If some demos failed, first check:\n"
            "1. DEEPSEEK_API_KEY is set\n"
            "2. llm config / base_url is correct\n"
            "3. network access to provider is available"
        )

    except Exception as exc:
        print("\n[FATAL] GeneLLMAdapter __main__ failed")
        print(exc)
        print(traceback.format_exc())
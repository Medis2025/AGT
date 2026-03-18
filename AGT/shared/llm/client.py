#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
client.py

AGT LLM Client
OpenAI-compatible (DeepSeek / vLLM / OpenRouter)

特点：
1. 支持 txt 输入
2. 支持 JSON / dict / list 输入
3. 自动转换 message content
4. 支持非流式 / 流式输出
5. 提供 text / dict / raw 三种接口
6. 支持从 llm.yaml 风格配置加载
7. 支持 timeout / retry
8. 支持直接传完整 messages
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Union

# 兼容单文件直接运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from openai import OpenAI

from AGT.shared.errors import LLMError


MessageContent = Union[str, Dict[str, Any], List[Any]]
Message = Dict[str, Any]


class LLMClient:
    """
    OpenAI-compatible LLM client for AGT.
    Works with DeepSeek / vLLM / OpenRouter and similar providers.
    """

    def __init__(
        self,
        model: str = "deepseek-chat",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: int = 60,
        max_retries: int = 2,
        top_p: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.top_p = top_p
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty

        api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        base_url = base_url or "https://api.deepseek.com"

        if not api_key:
            raise ValueError("LLM API key missing")

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
        )

    @classmethod
    def from_config(cls, llm_config: Dict[str, Any]) -> "LLMClient":
        """
        从 llm.yaml 风格配置中初始化 client。
        兼容两种传入方式：
        1) 直接传 config["llm"]
        2) 传整个 config，然后内部含 llm 键
        """
        cfg = llm_config.get("llm", llm_config)

        api_cfg = cfg.get("api", {})
        model_cfg = cfg.get("models", {})
        gen_cfg = cfg.get("generation", {})

        api_key_env = api_cfg.get("api_key_env", "DEEPSEEK_API_KEY")
        api_key = os.getenv(api_key_env)

        return cls(
            model=model_cfg.get("default", "deepseek-chat"),
            api_key=api_key,
            base_url=api_cfg.get("base_url", "https://api.deepseek.com"),
            temperature=gen_cfg.get("temperature", 0.0),
            max_tokens=gen_cfg.get("max_tokens", 2048),
            timeout=api_cfg.get("timeout", 60),
            max_retries=api_cfg.get("max_retries", 2),
            top_p=gen_cfg.get("top_p", 1.0),
            frequency_penalty=gen_cfg.get("frequency_penalty", 0.0),
            presence_penalty=gen_cfg.get("presence_penalty", 0.0),
        )

    def _normalize_content(self, content: MessageContent) -> str:
        """
        将 JSON / TXT 输入统一转成字符串。
        """
        if isinstance(content, str):
            return content

        try:
            return json.dumps(content, ensure_ascii=False, indent=2)
        except Exception as e:
            raise LLMError(
                message="Failed to serialize input content",
                details={
                    "error": str(e),
                    "content_type": str(type(content)),
                },
            ) from e

    def _build_messages(
        self,
        system: MessageContent,
        user: MessageContent,
    ) -> List[Message]:
        """
        构建标准 OpenAI messages。
        """
        return [
            {
                "role": "system",
                "content": self._normalize_content(system),
            },
            {
                "role": "user",
                "content": self._normalize_content(user),
            },
        ]

    def _completion_kwargs(
        self,
        messages: List[Message],
        stream: bool = False,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        统一构造 completion 请求参数。
        """
        return {
            "model": model or self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "top_p": self.top_p,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "stream": stream,
        }

    def _request_with_retry(self, **kwargs: Any) -> Any:
        """
        带重试的请求执行。
        """
        last_error: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                return self.client.chat.completions.create(**kwargs)
            except Exception as e:
                last_error = e
                if attempt < self.max_retries:
                    time.sleep(1.2 * (attempt + 1))
                else:
                    break

        raise LLMError(
            message="LLM request failed",
            details={
                "error": str(last_error),
                "model": kwargs.get("model"),
                "stream": kwargs.get("stream", False),
                "max_retries": self.max_retries,
            },
        ) from last_error

    def chat_raw(
        self,
        system: MessageContent,
        user: MessageContent,
        stream: bool = False,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Any:
        """
        使用 system + user 形式请求，返回原始 response。
        """
        messages = self._build_messages(system, user)
        kwargs = self._completion_kwargs(
            messages=messages,
            stream=stream,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return self._request_with_retry(**kwargs)

    def chat_messages_raw(
        self,
        messages: List[Message],
        stream: bool = False,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Any:
        """
        直接传完整 messages，返回原始 response。
        """
        kwargs = self._completion_kwargs(
            messages=messages,
            stream=stream,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return self._request_with_retry(**kwargs)

    def chat_text(
        self,
        system: MessageContent,
        user: MessageContent,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        返回非流式纯文本输出。
        """
        response = self.chat_raw(
            system=system,
            user=user,
            stream=False,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        try:
            content = response.choices[0].message.content
            return (content or "").strip()
        except Exception as e:
            raise LLMError(
                message="Failed to parse LLM text output",
                details={
                    "error": str(e),
                    "model": model or self.model,
                },
            ) from e

    def chat_messages_text(
        self,
        messages: List[Message],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        直接传完整 messages，返回非流式文本。
        """
        response = self.chat_messages_raw(
            messages=messages,
            stream=False,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        try:
            content = response.choices[0].message.content
            return (content or "").strip()
        except Exception as e:
            raise LLMError(
                message="Failed to parse LLM text output from messages",
                details={
                    "error": str(e),
                    "model": model or self.model,
                },
            ) from e

    def chat_stream(
        self,
        system: MessageContent,
        user: MessageContent,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Generator[str, None, None]:
        """
        返回流式文本块生成器。
        """
        response = self.chat_raw(
            system=system,
            user=user,
            stream=True,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        try:
            for chunk in response:
                if not getattr(chunk, "choices", None):
                    continue

                delta = chunk.choices[0].delta
                if delta is None:
                    continue

                piece = getattr(delta, "content", None)
                if piece:
                    yield piece
        except Exception as e:
            raise LLMError(
                message="Failed during LLM streaming",
                details={
                    "error": str(e),
                    "model": model or self.model,
                },
            ) from e

    def chat_messages_stream(
        self,
        messages: List[Message],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Generator[str, None, None]:
        """
        直接传完整 messages，返回流式文本块。
        """
        response = self.chat_messages_raw(
            messages=messages,
            stream=True,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        try:
            for chunk in response:
                if not getattr(chunk, "choices", None):
                    continue

                delta = chunk.choices[0].delta
                if delta is None:
                    continue

                piece = getattr(delta, "content", None)
                if piece:
                    yield piece
        except Exception as e:
            raise LLMError(
                message="Failed during LLM streaming from messages",
                details={
                    "error": str(e),
                    "model": model or self.model,
                },
            ) from e

    def chat_dict(
        self,
        system: MessageContent,
        user: MessageContent,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        返回结构化结果。
        """
        messages = self._build_messages(system, user)
        response = self.chat_raw(
            system=system,
            user=user,
            stream=False,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        try:
            result_text = (response.choices[0].message.content or "").strip()
            usage = getattr(response, "usage", None)
            finish_reason = response.choices[0].finish_reason if response.choices else None

            return {
                "success": True,
                "model": model or self.model,
                "messages": messages,
                "result": result_text,
                "usage": usage.model_dump() if hasattr(usage, "model_dump") else usage,
                "finish_reason": finish_reason,
            }
        except Exception as e:
            raise LLMError(
                message="Failed to parse LLM structured output",
                details={
                    "error": str(e),
                    "model": model or self.model,
                },
            ) from e

    def chat_messages_dict(
        self,
        messages: List[Message],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        直接传完整 messages，返回结构化结果。
        """
        response = self.chat_messages_raw(
            messages=messages,
            stream=False,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        try:
            result_text = (response.choices[0].message.content or "").strip()
            usage = getattr(response, "usage", None)
            finish_reason = response.choices[0].finish_reason if response.choices else None

            return {
                "success": True,
                "model": model or self.model,
                "messages": messages,
                "result": result_text,
                "usage": usage.model_dump() if hasattr(usage, "model_dump") else usage,
                "finish_reason": finish_reason,
            }
        except Exception as e:
            raise LLMError(
                message="Failed to parse LLM structured output from messages",
                details={
                    "error": str(e),
                    "model": model or self.model,
                },
            ) from e

    def chat(
        self,
        system: MessageContent,
        user: MessageContent,
        stream: bool = False,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Union[str, Generator[str, None, None]]:
        """
        兼容接口：
        - stream=False -> str
        - stream=True  -> generator
        """
        if stream:
            return self.chat_stream(
                system=system,
                user=user,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        return self.chat_text(
            system=system,
            user=user,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def chat_messages(
        self,
        messages: List[Message],
        stream: bool = False,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Union[str, Generator[str, None, None]]:
        """
        直接传完整 messages 的兼容接口。
        """
        if stream:
            return self.chat_messages_stream(
                messages=messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        return self.chat_messages_text(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )


if __name__ == "__main__":
    print("=== LLMClient Demo ===")

    # 你也可以在这里改成从配置文件加载
    # 例如：
    #
    # example_llm_config = {
    #     "llm": {
    #         "api": {
    #             "base_url": "https://api.deepseek.com",
    #             "api_key_env": "DEEPSEEK_API_KEY",
    #             "timeout": 60,
    #             "max_retries": 2,
    #         },
    #         "models": {
    #             "default": "deepseek-chat"
    #         },
    #         "generation": {
    #             "temperature": 0.0,
    #             "max_tokens": 2048,
    #             "top_p": 1.0,
    #             "frequency_penalty": 0.0,
    #             "presence_penalty": 0.0,
    #         }
    #     }
    # }
    # client = LLMClient.from_config(example_llm_config)

    client = LLMClient()

    print("\n--- TXT input / non-stream ---")
    try:
        result = client.chat_text(
            system="You are a helpful assistant.",
            user="Say hello in one short sentence.",
        )
        print(result)
    except Exception as e:
        print(f"TXT non-stream failed: {e}")

    print("\n--- JSON input / non-stream ---")
    try:
        result = client.chat_dict(
            system={
                "role": "biomedical assistant",
                "task": "explain gene briefly",
            },
            user={
                "gene": "TP53",
                "question": "what does this gene do",
            },
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    except Exception as e:
        print(f"JSON non-stream failed: {e}")

    print("\n--- TXT input / streaming ---")
    try:
        stream_gen = client.chat_stream(
            system="You are a helpful assistant.",
            user="Please introduce TP53 in 3 short sentences.",
        )

        collected: List[str] = []
        for chunk in stream_gen:
            print(chunk, end="", flush=True)
            collected.append(chunk)

        print("\n")
        print("--- Streaming merged result ---")
        print("".join(collected))
    except Exception as e:
        print(f"Streaming TXT failed: {e}")

    print("\n--- JSON input / streaming ---")
    try:
        stream_gen = client.chat(
            system={
                "role": "biomedical assistant",
                "style": "clear and concise",
            },
            user={
                "gene": "BRCA1",
                "question": "briefly explain its function",
            },
            stream=True,
        )

        collected = []
        for chunk in stream_gen:
            print(chunk, end="", flush=True)
            collected.append(chunk)

        print("\n")
        print("--- Streaming merged result ---")
        print("".join(collected))
    except Exception as e:
        print(f"Streaming JSON failed: {e}")

    print("\n--- Full messages / non-stream ---")
    try:
        messages = [
            {"role": "system", "content": "You are a concise biomedical assistant."},
            {"role": "user", "content": "What is EGFR? Reply in 2 short sentences."},
        ]
        result = client.chat_messages_text(messages=messages)
        print(result)
    except Exception as e:
        print(f"Messages non-stream failed: {e}")

    print("\n--- Full messages / streaming ---")
    try:
        messages = [
            {"role": "system", "content": "You are a concise biomedical assistant."},
            {"role": "user", "content": "Briefly explain BRCA2 in 3 short sentences."},
        ]
        stream_gen = client.chat_messages(messages=messages, stream=True)

        collected = []
        for chunk in stream_gen:
            print(chunk, end="", flush=True)
            collected.append(chunk)

        print("\n")
        print("--- Messages streaming merged result ---")
        print("".join(collected))
    except Exception as e:
        print(f"Messages streaming failed: {e}")
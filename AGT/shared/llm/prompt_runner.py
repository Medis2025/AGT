#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
prompt_runner.py

对 LLMClient 做一层轻量封装，方便：
1. 直接跑 text prompt
2. 直接跑 json prompt
3. 支持 stream
4. 统一 parser 接口
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Dict, Generator, Optional

# 兼容单文件直接运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from AGT.shared.llm.client import LLMClient, MessageContent
from AGT.shared.llm.parser import parse_json


class PromptRunner:
    """
    对 LLMClient 的高层调用封装
    """

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def run_text(
        self,
        system_prompt: MessageContent,
        user_prompt: MessageContent,
    ) -> str:
        """
        返回纯文本结果
        """
        return self.client.chat_text(
            system=system_prompt,
            user=user_prompt,
        )

    def run_stream(
        self,
        system_prompt: MessageContent,
        user_prompt: MessageContent,
    ) -> Generator[str, None, None]:
        """
        返回流式结果生成器
        """
        return self.client.chat_stream(
            system=system_prompt,
            user=user_prompt,
        )

    def run_json(
        self,
        system_prompt: MessageContent,
        user_prompt: MessageContent,
        parser: Optional[Callable[[str], Any]] = None,
    ) -> Any:
        """
        先拿文本，再解析成 JSON / 结构化结果
        """
        text = self.run_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        parser_func = parser or parse_json
        return parser_func(text)

    def run_dict(
        self,
        system_prompt: MessageContent,
        user_prompt: MessageContent,
    ) -> Dict[str, Any]:
        """
        返回结构化 dict，保留 messages 和 result
        """
        return self.client.chat_dict(
            system=system_prompt,
            user=user_prompt,
        )


if __name__ == "__main__":
    print("=== PromptRunner Demo ===")

    client = LLMClient()
    runner = PromptRunner(client)

    print("\n--- run_text demo ---")
    try:
        text_result = runner.run_text(
            system_prompt="You are a helpful assistant",
            user_prompt="Introduce TP53 in one short sentence.",
        )
        print(text_result)
    except Exception as e:
        print("run_text failed:", e)

    print("\n--- run_dict demo ---")
    try:
        dict_result = runner.run_dict(
            system_prompt={
                "role": "biomedical assistant",
                "style": "concise",
            },
            user_prompt={
                "gene": "BRCA1",
                "task": "brief introduction",
            },
        )
        print(dict_result)
    except Exception as e:
        print("run_dict failed:", e)

    print("\n--- run_json demo ---")
    try:
        json_result = runner.run_json(
            system_prompt=(
                'You are a helpful assistant. '
                'Return ONLY valid JSON like {"gene": "...", "category": "..."}'
            ),
            user_prompt="Give me TP53 in JSON format.",
        )
        print(json_result)
    except Exception as e:
        print("run_json failed:", e)

    print("\n--- run_stream demo ---")
    try:
        pieces = []
        for chunk in runner.run_stream(
            system_prompt="You are a helpful assistant",
            user_prompt="Explain EGFR in 2 short sentences.",
        ):
            print(chunk, end="", flush=True)
            pieces.append(chunk)
        print("\n")
        print("--- merged stream result ---")
        print("".join(pieces))
    except Exception as e:
        print("run_stream failed:", e)
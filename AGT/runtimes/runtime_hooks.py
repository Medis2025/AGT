#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Runtime Hooks

runtime_hooks.py

RuntimeHooks 定义 runtime 生命周期 hook。
"""

from __future__ import annotations

from typing import Any


class RuntimeHooks:
    """
    Runtime lifecycle hooks.
    """

    def before_run(self, state: Any) -> None:
        """
        Called before runtime pipeline starts.
        """
        pass

    def after_run(self, state: Any) -> None:
        """
        Called after runtime pipeline finishes.
        """
        pass

    def before_node(self, step: str, state: Any) -> None:
        """
        Called before node execution.
        """
        pass

    def after_node(self, step: str, state: Any) -> None:
        """
        Called after node execution.
        """
        pass

    def on_error(self, error: Exception, state: Any) -> None:
        """
        Called when runtime error occurs.
        """
        pass


if __name__ == "__main__":
    hooks = RuntimeHooks()

    print("RuntimeHooks demo:")
    hooks.before_run({})
    hooks.after_run({})
    print("Hooks executed successfully.")
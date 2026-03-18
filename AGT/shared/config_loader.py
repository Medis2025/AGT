#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
config_loader.py

AGT configuration loader

功能：
1. 自动加载 AGT/configs 下的 YAML 配置文件
2. 返回统一配置字典
3. 支持单个配置读取
4. 提供基础校验
5. 提供 AGT 根目录与 configs 目录自动定位

默认加载文件：
- defaults.yaml
- env.yaml
- gene_api.yaml
- llm.yaml
- runtime.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# 兼容单文件直接运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from AGT.shared.errors import ConfigError


DEFAULT_CONFIG_FILES = [
    "defaults.yaml",
    "env.yaml",
    "gene_api.yaml",
    "llm.yaml",
    "runtime.yaml",
]


class ConfigLoader:
    """
    AGT config loader
    """

    def __init__(
        self,
        project_root: Optional[str | Path] = None,
        config_dir: Optional[str | Path] = None,
        required_files: Optional[List[str]] = None,
    ) -> None:
        self.project_root = Path(project_root).resolve() if project_root else self._detect_project_root()
        self.config_dir = (
            Path(config_dir).resolve()
            if config_dir
            else self.project_root / "configs"
        )
        self.required_files = required_files or DEFAULT_CONFIG_FILES

    def _detect_project_root(self) -> Path:
        """
        自动定位 AGT 项目根目录。
        当前文件位置应为:
            AGT/shared/config_loader.py
        所以 project_root = parents[1]
        """
        return Path(__file__).resolve().parents[1]

    def _validate_config_dir(self) -> None:
        """
        校验 configs 目录是否存在。
        """
        if not self.config_dir.exists():
            raise ConfigError(
                message="Config directory does not exist",
                details={
                    "config_dir": str(self.config_dir),
                },
            )

        if not self.config_dir.is_dir():
            raise ConfigError(
                message="Config path is not a directory",
                details={
                    "config_dir": str(self.config_dir),
                },
            )

    def _validate_required_files(self) -> None:
        """
        校验必须的配置文件是否齐全。
        """
        missing = []
        for filename in self.required_files:
            file_path = self.config_dir / filename
            if not file_path.exists():
                missing.append(filename)

        if missing:
            raise ConfigError(
                message="Missing required config files",
                details={
                    "config_dir": str(self.config_dir),
                    "missing_files": missing,
                },
            )

    def _load_yaml_file(self, file_path: Path) -> Dict[str, Any]:
        """
        读取单个 YAML 文件。
        """
        try:
            with file_path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        except Exception as e:
            raise ConfigError(
                message="Failed to load YAML file",
                details={
                    "file_path": str(file_path),
                    "error": str(e),
                },
            ) from e

        if not isinstance(data, dict):
            raise ConfigError(
                message="Config file content must be a dictionary",
                details={
                    "file_path": str(file_path),
                    "loaded_type": str(type(data)),
                },
            )

        return data

    def load_one(self, filename: str) -> Dict[str, Any]:
        """
        加载单个配置文件。
        返回值会保留原始 yaml 顶层结构。
        例如:
            llm.yaml -> {"llm": {...}}
        """
        self._validate_config_dir()

        file_path = self.config_dir / filename
        if not file_path.exists():
            raise ConfigError(
                message="Config file not found",
                details={
                    "file_path": str(file_path),
                },
            )

        return self._load_yaml_file(file_path)

    def load_all(self) -> Dict[str, Any]:
        """
        加载全部默认配置文件，并返回统一 dict。

        返回格式示例:
        {
            "defaults": {...},
            "env": {...},
            "gene_api": {...},
            "llm": {...},
            "runtime": {...},
        }
        """
        self._validate_config_dir()
        self._validate_required_files()

        merged: Dict[str, Any] = {}

        for filename in self.required_files:
            file_path = self.config_dir / filename
            loaded = self._load_yaml_file(file_path)

            stem = Path(filename).stem

            # 优先使用文件名作为一级 key，避免不同 yaml 顶层结构不一致
            # 例如 llm.yaml 即使内部是 {"llm": {...}}，最终仍统一为 config["llm"]
            if stem in loaded and isinstance(loaded[stem], dict):
                merged[stem] = loaded[stem]
            else:
                merged[stem] = loaded

        return merged

    def list_available_configs(self) -> List[str]:
        """
        列出 configs 目录下所有 yaml 文件名。
        """
        self._validate_config_dir()
        return sorted([p.name for p in self.config_dir.glob("*.yaml")])


def load_config(
    project_root: Optional[str | Path] = None,
    config_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    快捷函数：加载全部配置
    """
    loader = ConfigLoader(
        project_root=project_root,
        config_dir=config_dir,
    )
    return loader.load_all()


def load_single_config(
    filename: str,
    project_root: Optional[str | Path] = None,
    config_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    快捷函数：加载单个配置文件
    """
    loader = ConfigLoader(
        project_root=project_root,
        config_dir=config_dir,
    )
    return loader.load_one(filename)


if __name__ == "__main__":
    print("=== AGT ConfigLoader Demo ===")

    try:
        loader = ConfigLoader()

        print("\n--- Project Root ---")
        print(loader.project_root)

        print("\n--- Config Directory ---")
        print(loader.config_dir)

        print("\n--- Available Config Files ---")
        for name in loader.list_available_configs():
            print("-", name)

        print("\n--- Load All Configs ---")
        config = loader.load_all()
        print("Loaded keys:", list(config.keys()))

        print("\n--- Example: llm config ---")
        llm_cfg = config.get("llm", {})
        print(llm_cfg)

        print("\n--- Example: runtime config ---")
        runtime_cfg = config.get("runtime", {})
        print(runtime_cfg)

        print("\n--- Example: load single file (env.yaml) ---")
        env_cfg = loader.load_one("env.yaml")
        print(env_cfg)

    except Exception as e:
        print(f"ConfigLoader failed: {e}")
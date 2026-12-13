"""設定檔載入與存檔。

設計：
- config.example.yaml 是「預設值」，config.yaml 是「使用者覆寫」。
  載入時把兩者深層合併，所以 config.yaml 只要寫想改的鍵，少寫的鍵自動用預設值，
  之後 example 新增欄位也不會讓舊的 config.yaml 壞掉。
- 帳密與金鑰不放 yaml，而是從環境變數（.env）讀。
"""

from __future__ import annotations

import copy
import os
import threading
from pathlib import Path
from typing import Any

import yaml

# server/ 目錄，所有相對路徑都以這裡為基準
SERVER_DIR = Path(__file__).resolve().parent
EXAMPLE_PATH = SERVER_DIR / "config.example.yaml"
DEFAULT_PATH = SERVER_DIR / "config.yaml"


def deep_merge(base: dict, override: dict) -> dict:
    """遞迴合併兩個 dict：override 的值蓋過 base，回傳新 dict（不改動輸入）。"""
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _load_dotenv() -> None:
    """讀取 server/.env 到環境變數；沒裝 python-dotenv 就自己簡單解析。"""
    env_path = SERVER_DIR / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
    except ImportError:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class Config:
    """執行中的設定。執行緒安全：網頁存檔與分析執行緒讀取可同時發生。"""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else Path(os.environ.get("CONFIG_PATH", DEFAULT_PATH))
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {}
        _load_dotenv()
        self.reload()

    # ---------- 讀取 ----------
    def reload(self) -> None:
        defaults = yaml.safe_load(EXAMPLE_PATH.read_text(encoding="utf-8")) or {}
        user: dict = {}
        if self.path.exists():
            user = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        with self._lock:
            self._data = deep_merge(defaults, user)

    def get(self, dotted: str, default: Any = None) -> Any:
        """用點號路徑取值，例如 cfg.get("behaviors.B1_phone")。"""
        with self._lock:
            node: Any = self._data
            for part in dotted.split("."):
                if not isinstance(node, dict) or part not in node:
                    return default
                node = node[part]
            return copy.deepcopy(node)

    def as_dict(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._data)

    # ---------- 寫入 ----------
    def update(self, patch: dict) -> dict:
        """把 patch 合併進目前設定並寫回 config.yaml，回傳合併後的完整設定。"""
        with self._lock:
            merged = deep_merge(self._data, patch)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # 先寫暫存檔再改名，避免寫到一半當機留下壞掉的設定檔
            tmp = self.path.with_suffix(".yaml.tmp")
            tmp.write_text(
                yaml.safe_dump(merged, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            tmp.replace(self.path)
            self._data = merged
            return copy.deepcopy(merged)

    # ---------- 輔助 ----------
    def data_dir(self) -> Path:
        """資料目錄（SQLite、截圖），相對路徑以 server/ 為基準。"""
        p = Path(self.get("data_dir", "data"))
        if not p.is_absolute():
            p = SERVER_DIR / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    @staticmethod
    def secret(name: str) -> str | None:
        """從環境變數取金鑰；不存在回傳 None。"""
        value = os.environ.get(name)
        return value or None

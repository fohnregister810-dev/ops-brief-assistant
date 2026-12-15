"""Демонстрационный Telegram-транспорт: только печать в поток, без сети."""

from __future__ import annotations

import sys
from typing import TextIO


class DemoTelegramNotifier:
    def __init__(self, stream: TextIO | None = None) -> None:
        self.stream = stream if stream is not None else sys.stdout

    def send(self, message: str) -> None:
        if not message.strip():
            raise ValueError("Нельзя отправить пустое демо-сообщение")
        first, *rest = message.splitlines()
        lines = [f"[DEMO][Telegram] {first}"]
        lines.extend(f"    {line}" if line else "" for line in rest)
        print("\n".join(lines), file=self.stream, flush=True)

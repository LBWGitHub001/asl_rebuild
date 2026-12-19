"""在 stderr 上绘制阶段进度条，不依赖 tqdm。"""

from __future__ import annotations

import sys
from collections.abc import Iterable, Iterator
from typing import TypeVar

T = TypeVar("T")
_BAR_WIDTH = 28


def track(
    items: Iterable[T], desc: str, total: int | None = None
) -> Iterator[T]:
    """遍历 ``items`` 并在 stderr 刷新一行进度条。

    Args:
      items: 待遍历序列。
      desc: 进度条左侧说明。
      total: 已知长度。缺省时若序列无 ``len`` 则先物化成 list。

    Yields:
      ``items`` 中的元素，顺序不变。
    """
    if total is None:
        if hasattr(items, "__len__"):
            total = len(items)  # type: ignore[arg-type]
        else:
            items = list(items)
            total = len(items)
    n_total = max(int(total), 1)
    for index, item in enumerate(items, 1):
        filled = int(_BAR_WIDTH * index / n_total)
        bar = "#" * filled + "-" * (_BAR_WIDTH - filled)
        percent = 100.0 * index / n_total
        print(
            f"\r{desc} [{bar}] {index}/{total} {percent:5.1f}%",
            end="",
            file=sys.stderr,
            flush=True,
        )
        yield item
    print(file=sys.stderr, flush=True)

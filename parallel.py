"""为独立帧、帧对和三维簇提供有界并行计算。"""

import argparse
import os
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def add_jobs(parser: argparse.ArgumentParser) -> None:
    """注册并行度选项，默认最多使用八个线程。

    Args:
        parser: 当前阶段的命令行解析器，原地添加选项。
    """
    parser.add_argument(
        "--jobs",
        type=positive_jobs,
        default=min(8, os.cpu_count() or 1),
        help="并行线程数，1 表示串行",
    )


def positive_jobs(value: str) -> int:
    """解析线程或进程数量。

    Args:
        value: 命令行中的整数文本。

    Returns:
        正整数并行度。

    Raises:
        ValueError: 输入不是整数。
        argparse.ArgumentTypeError: 并行度小于一。
    """
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("并行度必须为正整数")
    return count


def ordered_map(
    fn: Callable[[T], R], items: Iterable[T], jobs: int
) -> Iterator[R]:
    """限制在途任务数量，按输入顺序返回结果。

    Args:
        fn: 只读共享输入的线程安全计算函数。
        items: 在调用线程中顺序读取的任务。
        jobs: 最大线程数，1 时直接在调用线程执行。

    Yields:
        各项结果。工作线程异常在读取对应结果时传播。

    Raises:
        ValueError: 并行度小于一。
    """
    if jobs < 1:
        raise ValueError("并行度必须为正整数")
    if jobs == 1:
        yield from map(fn, items)
        return
    # 完整帧对映射较大，限制预取量以免慢任务阻塞时积压全部结果。
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = deque()
        for item in items:
            pending.append(pool.submit(fn, item))
            if len(pending) >= 2 * jobs:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()

"""阶段缓存：身份一致且产物齐全时跳过重算。"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path


def stamp(path: Path) -> dict:
    """记录文件大小与修改时间，供缓存身份比对。

    Args:
      path: 已存在的输入或产物路径。

    Returns:
      含路径、字节数和纳秒修改时间的字典。
    """
    info = path.stat()
    return {
        "path": str(path),
        "size": int(info.st_size),
        "mtime_ns": int(info.st_mtime_ns),
    }


def identity_digest(identity: dict) -> str:
    """把缓存身份编码成稳定摘要。

    Args:
      identity: 可 JSON 序列化的身份字典。

    Returns:
      SHA-256 十六进制摘要。
    """
    blob = json.dumps(identity, sort_keys=True, ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(blob).hexdigest()


def cache_hit(cache_path: Path, identity: dict, required: list[Path]) -> bool:
    """判断当前身份能否复用已有产物。

    产物必须齐全。若还没有 ``cache.json``，把现有产物收编为当前身份的缓存。
    身份变化后必须重算。

    Args:
      cache_path: 阶段目录中的 ``cache.json``。
      identity: 本次运行身份。
      required: 命中时必须存在的产物。

    Returns:
      可以跳过重算则为真。
    """
    if not all(path.exists() for path in required):
        return False
    digest = identity_digest(identity)
    if cache_path.is_file():
        try:
            saved = json.loads(cache_path.read_text(encoding="utf-8"))
            return saved["digest"] == digest
        except (KeyError, TypeError, ValueError):
            return False
    write_cache(cache_path, identity)
    return True


def write_cache(cache_path: Path, identity: dict) -> None:
    """写入本次运行的缓存身份。

    Args:
      cache_path: 目标 ``cache.json``。
      identity: 本次运行身份。
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"digest": identity_digest(identity), "identity": identity}
    # 同目录原子替换，防止读到尚未写完的 JSON。
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=cache_path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            temporary.replace(cache_path)
        finally:
            temporary.unlink(missing_ok=True)


def skip_if_cached(
    overwrite: bool,
    cache_path: Path,
    identity: dict,
    required: list[Path],
    label: str,
) -> bool:
    """缓存命中时打印说明并返回真。

    Args:
      overwrite: 为真时强制重算。
      cache_path: 阶段 ``cache.json``。
      identity: 本次运行身份。
      required: 命中所需产物。
      label: 日志中的阶段名。

    Returns:
      已跳过重算则为真。
    """
    if overwrite:
        return False
    if not cache_hit(cache_path, identity, required):
        return False
    print(f"cache hit {label}: {cache_path.parent}", flush=True)
    return True


def input_digest(*sources: tuple[Path, str]) -> str:
    """按文件元数据识别上游变化，避免重复读取大数组。

    Args:
        sources: 各输入目录与相对 glob 模式。

    Returns:
        包含路径、大小和修改时间的稳定摘要，新增或删除文件也会改变它。
    """
    return identity_digest(
        {
            str(root / pattern): [stamp(p) for p in sorted(root.glob(pattern))]
            for root, pattern in sources
        }
    )


def vote_products(folder: Path) -> list[Path]:
    """列出投票清单要求的文件，避免误用只有目录的残缺缓存。

    Args:
        folder: 单一分支的投票输出目录。

    Returns:
        汇总、清单和各帧票图。清单损坏时要求重新生成。
    """
    manifest = folder / "manifest.json"
    products = [manifest, folder / "summary.json"]
    if not manifest.is_file():
        return products
    try:
        frames = json.loads(manifest.read_text(encoding="utf-8"))["frames"]
        if frames:
            return products + [
                folder / "votes" / (row["stem"] + ".npy") for row in frames
            ]
    except (ValueError, KeyError, TypeError):
        pass
    return [folder / ".invalid_manifest"]

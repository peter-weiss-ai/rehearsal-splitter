"""Atomic file writing: a reader never sees a half-written file.

Data goes to a temporary file in the destination folder, which is renamed
over the destination only after it was written completely. If the write
fails or is interrupted with Ctrl-C, the temporary file is removed and the
destination is left as it was. A process killed outright (SIGTERM, SIGKILL)
leaves the destination as it was but can leave a '.tmp-*' file in its folder.
"""
from __future__ import annotations

import os
import stat
import tempfile
from contextlib import contextmanager
from typing import IO, Any, Iterator, Optional, Union

PathLike = Union[str, "os.PathLike[str]"]


def _permissions(path: str) -> int:
    """Mode for the new file: the old file's read, write and execute bits, or the usual default.

    The setuid, setgid and sticky bits are not copied, and a symbolic link
    (which the rename replaces) gives the default, not its target's mode.
    """
    try:
        info = os.lstat(path)
    except OSError:
        info = None
    if info is not None and stat.S_ISREG(info.st_mode):
        return info.st_mode & 0o777
    mask = os.umask(0)
    os.umask(mask)
    return 0o666 & ~mask


@contextmanager
def atomic_open(path: PathLike, mode: str = "wb", encoding: Optional[str] = None) -> Iterator[IO[Any]]:
    """Open a temporary file for writing that replaces `path` when the block ends.

    The folder is created if needed. A file that already exists keeps its
    read, write and execute permissions; a new one, or one that replaces a
    symbolic link, gets the same permissions `open` would give it.

    Args:
        path: the destination.
        mode: 'wb' for bytes or 'w' for text.
        encoding: text encoding, for mode 'w'.
    """
    if mode not in ("wb", "w"):
        raise ValueError("mode must be 'wb' or 'w'")
    target = os.fspath(path)
    folder = os.path.dirname(os.path.abspath(target))
    os.makedirs(folder, exist_ok=True)
    suffix = os.path.splitext(target)[1]
    try:
        fd, temporary = tempfile.mkstemp(dir=folder, prefix=".tmp-", suffix=suffix)
    except OSError as exc:
        # Name the file the caller asked for, not the temporary one.
        raise type(exc)(exc.errno, exc.strerror, target) from None
    try:
        with os.fdopen(fd, mode, encoding=encoding) as handle:
            yield handle
        os.chmod(temporary, _permissions(target))
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise

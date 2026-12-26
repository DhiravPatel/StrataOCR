"""Name, type, size, times and inode of every entry of a directory, as one stream of bytes.

macOS answers this for a whole directory at once with ``getattrlistbulk(2)``. One ``lstat`` per file took six to seven
times as long on a set of 760,000 crops: every call has to create a vnode, and the system keeps only some 260,000 of
them. Other systems use ``os.scandir`` and ``lstat``. Both give records of the same layout, so ``decode`` reads either.
"""

from __future__ import annotations

import ctypes
import os
import stat
import struct
import sys
from collections.abc import Iterator
from typing import Any, NamedTuple

_BUFFER = 1 << 20
_HIDDEN = ord(".")
# From <sys/attr.h>. The system packs the attributes in this order.
_COMMON = (0x80000000  # which attributes follow
           | 0x00000001 | 0x00000008  # name, type
           | 0x00000400 | 0x00000800  # time of the last change of the content, of the file's status
           | 0x02000000)  # inode number
_FILE = 0x00000200  # size; given for regular files only
_REGULAR = 1  # VREG
# Length of the record, five sets of attributes, offset (from its own position) and length of the name, type,
# two times as seconds and nanoseconds, inode. The size (files only) and the name follow.
_RECORD = struct.Struct("=I5IiIIqqqqQ")
_SIZE = struct.Struct("=q")
_NAME_FIELD = 24  # position of the name's offset


class Entry(NamedTuple):
    name: bytes
    regular: bool  # False for symbolic links, directories and everything else
    size: int
    mtime_ns: int
    ctime_ns: int
    inode: int


class _AttrList(ctypes.Structure):
    _fields_ = [("bitmapcount", ctypes.c_ushort), ("reserved", ctypes.c_uint16), ("common", ctypes.c_uint32),
                ("volume", ctypes.c_uint32), ("directory", ctypes.c_uint32), ("file", ctypes.c_uint32),
                ("fork", ctypes.c_uint32)]


def _system_call() -> Any:
    if sys.platform != "darwin":
        return None
    call = getattr(ctypes.CDLL(None, use_errno=True), "getattrlistbulk", None)
    if call is not None:
        call.restype = ctypes.c_int
        call.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64]
    return call


_getattrlistbulk = _system_call()


def read_directory(fd: int) -> Iterator[bytes]:
    """The records of the directory open as ``fd``, many at a time, in the order of the file system. Hidden entries
    (``.DS_Store``, ``._x``) are left out: Finder writes them when somebody looks at a folder."""
    return _scan(fd) if _getattrlistbulk is None else _bulk(fd)


def _bulk(fd: int) -> Iterator[bytes]:
    wanted = _AttrList(5, 0, _COMMON, 0, 0, _FILE, 0)
    buffer = ctypes.create_string_buffer(_BUFFER)
    octets = memoryview(buffer).cast("B")
    words = octets.cast("I")
    while True:
        n = _getattrlistbulk(fd, ctypes.byref(wanted), buffer, _BUFFER, 0)
        if n < 0:
            raise OSError(ctypes.get_errno(), "getattrlistbulk failed")
        if n == 0:
            return
        end, hidden = 0, []
        for _ in range(n):
            at, length = end >> 2, words[end >> 2]
            if length < _RECORD.size or length % 4 or end + length > _BUFFER or words[at + 1] != _COMMON:
                raise OSError("getattrlistbulk returned an incomplete record")
            if octets[end + _NAME_FIELD + words[at + 6]] == _HIDDEN:
                hidden.append((end, end + length))
            end += length
        start = 0
        for first, last in hidden:
            yield bytes(octets[start:first])
            start = last
        yield bytes(octets[start:end])


def _scan(fd: int) -> Iterator[bytes]:
    with os.scandir(fd) as entries:
        for entry in entries:
            name = os.fsencode(entry.name)
            if name[0] == _HIDDEN:
                continue
            s = entry.stat(follow_symlinks=False)
            regular = stat.S_ISREG(s.st_mode)
            size = _SIZE.pack(s.st_size) if regular else b""
            text = name + bytes(8 - len(name) % 8)
            offset = _RECORD.size + len(size)
            yield _RECORD.pack(offset + len(text), _COMMON, 0, 0, _FILE if regular else 0, 0, offset - _NAME_FIELD,
                               len(name) + 1, _REGULAR if regular else 0, *divmod(s.st_mtime_ns, 10**9),
                               *divmod(s.st_ctime_ns, 10**9), s.st_ino) + size + text


def decode(records: bytes) -> Iterator[Entry]:
    at = 0
    while at < len(records):
        length, _, _, _, file, _, offset, name, kind, ms, mn, cs, cn, inode = _RECORD.unpack_from(records, at)
        regular = kind == _REGULAR and file == _FILE
        first = at + _NAME_FIELD + offset
        yield Entry(records[first:first + name - 1], regular,
                    _SIZE.unpack_from(records, at + _RECORD.size)[0] if regular else 0,
                    ms * 10**9 + mn, cs * 10**9 + cn, inode)
        at += length

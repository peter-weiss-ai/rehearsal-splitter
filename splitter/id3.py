"""A small ID3v2.3 tag writer for MP3 files, in pure Python.

It writes the frames music players actually show: title, artist, album,
track number, year, genre and front-cover art. Retagging replaces the tag at
the start of the file and leaves every byte of audio after it untouched, so
no re-encoding happens. By default the fields of the old tag (version 2.3 or
2.4) that are not being changed are read and written again, and any other
frame that cannot be carried over (comments, lyrics, other pictures), or a
second tag after the first, is reported by name rather than dropped silently.

Layout written (ID3v2.3, see id3.org):

    header   'ID3' 0x03 0x00 flags=0 size (4 bytes, 7 bits each, "syncsafe")
    frames   id (4 ASCII) size (4 bytes big-endian) flags (2 bytes) payload
    padding  zero bytes, optional

Text frames are written as ISO-8859-1 when possible and as UTF-16 with a byte
order mark otherwise, which is what ID3v2.3 allows.
"""
from __future__ import annotations

import os
import struct
from dataclasses import dataclass, fields, replace
from typing import Dict, Iterator, List, Optional, Tuple, Union

from . import SplitterError
from .atomic import atomic_open

PathLike = Union[str, "os.PathLike[str]"]

_HEADER_SIZE = 10
_MAX_TAG_SIZE = (1 << 28) - 1
"""Largest size a syncsafe 28-bit integer can hold (256 MiB)."""

_MAX_TRACK_DIGITS = 9
"""Longest track number or total read from an old tag; longer ones are dropped, not parsed."""

_SYNC_SEARCH_BYTES = 64 * 1024
"""Longest run of zero padding allowed between the tag and the first MPEG frame header."""

_TEXT_FRAMES = {"TIT2": "title", "TPE1": "artist", "TALB": "album", "TCON": "genre"}
"""Text frames read back from an old tag, and the `Tags` field each one fills."""

_FIELD_FRAMES = {
    "title": "TIT2", "artist": "TPE1", "album": "TALB", "genre": "TCON",
    "track": "TRCK", "year": "TYER", "cover": "APIC",
}  # fmt: skip
"""The frame each `Tags` field is written to (the track total shares TRCK)."""

_TEXT_CODECS = {0: "latin-1", 1: "utf-16", 2: "utf-16-be", 3: "utf-8"}
"""ID3 text encoding byte to Python codec (2 and 3 exist only in version 2.4)."""


class ID3Error(SplitterError):
    """A tag could not be written, or the file does not look like an MP3."""


@dataclass(frozen=True)
class Tags:
    """The fields this module can write. Fields left as None are not written.

    Attributes:
        title: song title (TIT2).
        artist: performer (TPE1).
        album: album name (TALB).
        track: track number, 1 or more (TRCK).
        track_total: number of tracks on the album; written as 'track/total'.
        year: four-digit year (TYER).
        genre: free-text genre (TCON).
        cover: JPEG or PNG image bytes, embedded as the front cover (APIC).
    """

    title: Optional[str] = None
    artist: Optional[str] = None
    album: Optional[str] = None
    track: Optional[int] = None
    track_total: Optional[int] = None
    year: Optional[int] = None
    genre: Optional[str] = None
    cover: Optional[bytes] = None


def syncsafe(value: int) -> bytes:
    """Encode an integer below 2**28 as four bytes of seven bits each."""
    if not 0 <= value <= _MAX_TAG_SIZE:
        raise ID3Error(f"tag is too large for ID3v2 ({value} bytes)")
    return bytes(((value >> 21) & 0x7F, (value >> 14) & 0x7F, (value >> 7) & 0x7F, value & 0x7F))


def unsyncsafe(data: bytes) -> int:
    """Decode four syncsafe bytes back to an integer."""
    if len(data) != 4 or any(byte & 0x80 for byte in data):
        raise ID3Error("damaged ID3 header: size bytes are not syncsafe")
    return (data[0] << 21) | (data[1] << 14) | (data[2] << 7) | data[3]


def _frame(frame_id: str, payload: bytes) -> bytes:
    return frame_id.encode("ascii") + struct.pack(">I", len(payload)) + b"\x00\x00" + payload


def _text_payload(text: str) -> bytes:
    """Encoding byte plus the text: ISO-8859-1 if it fits, else UTF-16 with BOM."""
    clean = text.replace("\x00", "").strip()
    try:
        return b"\x00" + clean.encode("latin-1")
    except UnicodeEncodeError:
        return b"\x01" + clean.encode("utf-16")


def image_mime(data: bytes) -> str:
    """Return the MIME type of JPEG or PNG image bytes.

    Raises:
        ID3Error: the bytes are neither JPEG nor PNG.
    """
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    raise ID3Error("cover art must be a JPEG or PNG image")


def _whole(value: object) -> bool:
    """True for an int that is not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _check(tags: Tags) -> None:
    for name in ("title", "artist", "album", "genre"):
        value = getattr(tags, name)
        if value is not None and not isinstance(value, str):
            raise ID3Error(f"{name} must be text")
    if tags.track is not None and (not _whole(tags.track) or tags.track < 1):
        raise ID3Error(f"track must be a whole number of 1 or more, got {tags.track!r}")
    if tags.track_total is not None:
        if tags.track is None:
            raise ID3Error("track_total needs a track number")
        if not _whole(tags.track_total) or tags.track_total < tags.track:
            raise ID3Error("track_total must be a whole number no smaller than track")
    if tags.year is not None and (not _whole(tags.year) or not 1000 <= tags.year <= 9999):
        raise ID3Error(f"year must be a four-digit number, got {tags.year!r}")


def build_tag(tags: Tags, padding: int = 0) -> bytes:
    """Return a complete ID3v2.3 tag for `tags`.

    Args:
        tags: the fields to write.
        padding: zero bytes to append, so a later retag can grow in place.

    Raises:
        ID3Error: a field has the wrong type or range, or the cover is not JPEG or PNG.
    """
    _check(tags)
    if padding < 0:
        raise ID3Error("padding must not be negative")
    frames: List[bytes] = []
    texts = (
        ("TIT2", tags.title),
        ("TPE1", tags.artist),
        ("TALB", tags.album),
        ("TCON", tags.genre),
    )
    for frame_id, value in texts:
        if value is not None:
            frames.append(_frame(frame_id, _text_payload(value)))
    if tags.track is not None:
        track = str(tags.track) if tags.track_total is None else f"{tags.track}/{tags.track_total}"
        frames.append(_frame("TRCK", _text_payload(track)))
    if tags.year is not None:
        frames.append(_frame("TYER", _text_payload(str(tags.year))))
    if tags.cover is not None:
        mime = image_mime(tags.cover)
        # encoding 0, MIME type, picture type 3 (front cover), empty description
        payload = b"\x00" + mime.encode("ascii") + b"\x00" + b"\x03" + b"\x00" + tags.cover
        frames.append(_frame("APIC", payload))
    body = b"".join(frames) + b"\x00" * padding
    return b"ID3\x03\x00\x00" + syncsafe(len(body)) + body


def leading_tag_size(data: bytes) -> int:
    """Return the number of bytes taken by ID3v2 tags at the start of `data` (0 if none).

    Several tags in a row are counted together. A version 2.4 footer, if
    present, is included.

    Raises:
        ID3Error: a tag header is damaged or claims more bytes than the file has.
    """
    position = 0
    while data[position : position + 3] == b"ID3":
        header = data[position : position + _HEADER_SIZE]
        if len(header) < _HEADER_SIZE:
            raise ID3Error("damaged ID3 tag: header is cut short")
        size = _HEADER_SIZE + unsyncsafe(header[6:10])
        if header[3] == 4 and header[5] & 0x10:
            size += _HEADER_SIZE  # v2.4 footer
        if position + size > len(data):
            raise ID3Error("damaged ID3 tag: it claims to be longer than the file")
        position += size
    return position


def is_mpeg_header(header: bytes) -> bool:
    """True if four bytes form a valid MPEG audio frame header.

    Checks the 11-bit sync word and rejects the reserved values of version,
    layer, bitrate and sample rate, so random bytes rarely pass.
    """
    if len(header) < 4 or header[0] != 0xFF or header[1] & 0xE0 != 0xE0:
        return False
    version = (header[1] >> 3) & 0x03
    layer = (header[1] >> 1) & 0x03
    bitrate = header[2] >> 4
    sample_rate = (header[2] >> 2) & 0x03
    return version != 1 and layer != 0 and bitrate != 15 and sample_rate != 3


def _looks_like_mpeg(audio: bytes) -> bool:
    """True if `audio` starts, after optional zero padding, with an MPEG frame header.

    Other formats (WAV, FLAC, Ogg, MP4) start with their own signature, so
    they fail this check instead of being tagged and damaged.
    """
    window = audio[:_SYNC_SEARCH_BYTES]
    start = len(window) - len(window.lstrip(b"\x00"))
    return is_mpeg_header(window[start : start + 4])


def audio_bytes(data: bytes) -> bytes:
    """Return the bytes of an MP3 file after its leading ID3v2 tags."""
    return data[leading_tag_size(data) :]


@dataclass(frozen=True)
class OldTag:
    """What `read_tag` could read from the first ID3v2 tag of a file.

    Attributes:
        tags: the fields this module writes, as found in the old tag.
        other_frames: ids of the frames that cannot be carried over, in file
            order, for example ('COMM', 'USLT'); also any frame that is
            compressed, encrypted or holds a value this module rejects, and
            'second ID3 tag' when another tag follows the first.
        complete: False when part of the tag could not be read (an
            unsupported version or a damaged frame); fields after that point
            are not in `tags`.
    """

    tags: Tags
    other_frames: Tuple[str, ...]
    complete: bool


def _unsynchronize_undo(data: bytes) -> bytes:
    """Reverse ID3 unsynchronization, which inserts 0x00 after every 0xFF."""
    return data.replace(b"\xff\x00", b"\xff")


def _text_value(payload: bytes) -> Optional[str]:
    """The first value of a text frame, or None if it is empty or cannot be decoded."""
    if not payload or payload[0] not in _TEXT_CODECS:
        return None
    try:
        text = payload[1:].decode(_TEXT_CODECS[payload[0]])
    except UnicodeDecodeError:
        return None
    text = text.split("\x00")[0].strip()  # version 2.4 separates several values with NUL
    return text or None


def _front_cover(payload: bytes) -> Optional[bytes]:
    """The image bytes of an APIC frame if it is a JPEG or PNG front cover, else None."""
    if len(payload) < 4 or payload[0] not in _TEXT_CODECS:
        return None
    mime_end = payload.find(b"\x00", 1)
    if mime_end < 0 or mime_end + 2 > len(payload) or payload[mime_end + 1] != 3:
        return None
    position = mime_end + 2  # the description follows, ended by one or two zero bytes
    wide = payload[0] in (1, 2)
    while position < len(payload):
        if not wide and payload[position] == 0:
            position += 1
            break
        if wide and payload[position : position + 2] == b"\x00\x00":
            position += 2
            break
        position += 2 if wide else 1
    else:
        return None
    image = payload[position:]
    try:
        image_mime(image)
    except ID3Error:
        return None
    return image


def _frames(body: bytes, version: int) -> Iterator[Tuple[str, int, bytes]]:
    """Yield (frame id, format flags, payload) for every frame of a tag body.

    Raises:
        ID3Error: a frame header is damaged or claims more bytes than the tag has.
    """
    position = 0
    while position + _HEADER_SIZE <= len(body) and body[position] != 0:
        frame_id = body[position : position + 4]
        if not all(48 <= c <= 57 or 65 <= c <= 90 for c in frame_id):
            raise ID3Error(f"damaged ID3 frame header at byte {position} of the tag")
        raw_size = body[position + 4 : position + 8]
        size = unsyncsafe(raw_size) if version == 4 else struct.unpack(">I", raw_size)[0]
        end = position + _HEADER_SIZE + size
        if end > len(body):
            raise ID3Error(f"ID3 frame {frame_id.decode('ascii')} is longer than the tag")
        yield frame_id.decode("ascii"), body[position + 9], body[position + _HEADER_SIZE : end]
        position = end


def read_tag(data: bytes) -> OldTag:
    """Read the fields this module writes from the first ID3v2 tag of `data`.

    Versions 2.3 and 2.4 are read, including unsynchronized tags and an
    extended header. Version 2.2 (three-letter frame ids) is not: it gives
    an empty, incomplete result. A file without a tag gives an empty,
    complete result.
    """
    if data[:3] != b"ID3" or len(data) < _HEADER_SIZE:
        return OldTag(Tags(), (), True)
    version, flags = data[3], data[5]
    if version not in (3, 4):
        return OldTag(Tags(), (f"ID3v2.{version} tag",), False)
    try:
        size = unsyncsafe(data[6:10])
    except ID3Error:
        return OldTag(Tags(), (), False)
    body = data[_HEADER_SIZE : _HEADER_SIZE + size]
    if version == 3 and flags & 0x80:
        body = _unsynchronize_undo(body)
    if flags & 0x40 and len(body) >= 4:  # extended header: skip it
        if version == 3:
            body = body[4 + struct.unpack(">I", body[:4])[0] :]
        else:
            try:
                body = body[unsyncsafe(body[:4]) :]
            except ID3Error:
                return OldTag(Tags(), (), False)
    found: Dict[str, object] = {}
    other: List[str] = []
    complete = True
    try:
        for frame_id, frame_flags, payload in _frames(body, version):
            payload = _frame_payload(payload, frame_flags, version, bool(flags & 0x80))
            key, value = _frame_value(frame_id, payload) if payload is not None else ("", None)
            if value is None or key in found:
                other.append(frame_id)
            else:
                found[key] = value
    except ID3Error:
        complete = False
    track_text = found.pop("TRCK", None)
    if track_text is not None:
        number, _, total = str(track_text).partition("/")
        number, total = number.strip(), total.strip()
        if number.isdecimal() and len(number) <= _MAX_TRACK_DIGITS and int(number) >= 1:
            found["track"] = int(number)
            if total.isdecimal() and len(total) <= _MAX_TRACK_DIGITS and int(total) >= int(number):
                found["track_total"] = int(total)
        else:
            other.append("TRCK")
    end = _HEADER_SIZE + size + (_HEADER_SIZE if version == 4 and flags & 0x10 else 0)
    if data[end : end + 3] == b"ID3":
        other.append("second ID3 tag")  # retagging replaces every leading tag
    return OldTag(Tags(**found), tuple(dict.fromkeys(other)), complete)


def _frame_payload(payload: bytes, frame_flags: int, version: int, tag_unsync: bool) -> Optional[bytes]:
    """The readable payload of a frame, or None if it is compressed, encrypted or grouped."""
    if version == 3:
        # %ijk00000: compression, encryption, grouping
        return None if frame_flags & 0xE0 else payload
    # %0h00kmnp: grouping, compression, encryption, unsynchronization, data length
    if frame_flags & 0x4C:
        return None
    if frame_flags & 0x02 or tag_unsync:
        payload = _unsynchronize_undo(payload)
    if frame_flags & 0x01:
        payload = payload[4:]  # a syncsafe data length comes first
    return payload


def _frame_value(frame_id: str, payload: bytes) -> Tuple[str, object]:
    """(key, value) of a frame this module reads; the value is None for anything else."""
    if frame_id in _TEXT_FRAMES:
        return _TEXT_FRAMES[frame_id], _text_value(payload)
    if frame_id == "TRCK":
        return "TRCK", _text_value(payload)
    if frame_id in ("TYER", "TDRC"):
        year = (_text_value(payload) or "")[:4]
        return "year", int(year) if year.isdecimal() and int(year) >= 1000 else None
    if frame_id == "APIC":
        return "cover", _front_cover(payload)
    return "", None


@dataclass(frozen=True)
class RetagResult:
    """What `retag` did.

    Attributes:
        size: size of the new tag in bytes.
        kept: names of the fields taken over from the old tag, for example ('artist', 'cover').
        dropped: ids of frames of the old tag that were not carried over.
        old_tag_complete: False when part of the old tag could not be read.
        dropped_track_total: the old track total, when `merge` did not keep it
            because it is smaller than the track number or there is no track
            number; else None.
        track: the track number written, or None.
    """

    size: int
    kept: Tuple[str, ...]
    dropped: Tuple[str, ...]
    old_tag_complete: bool
    dropped_track_total: Optional[int] = None
    track: Optional[int] = None


def merge(new: Tags, old: Tags) -> Tuple[Tags, Tuple[str, ...]]:
    """Fill the fields `new` leaves as None from `old`.

    The old track total is kept only while it is still at least the track
    number, so `--track 13` on a file tagged '3/12' drops the total rather
    than writing an impossible '13/12'.

    Returns:
        (merged tags, names of the fields taken from `old`).
    """
    values: Dict[str, object] = {}
    kept: List[str] = []
    for field in fields(Tags):
        mine, theirs = getattr(new, field.name), getattr(old, field.name)
        if mine is None and theirs is not None:
            values[field.name] = theirs
            kept.append(field.name)
    merged = replace(new, **values)
    if "track_total" in values and (merged.track is None or merged.track_total < merged.track):
        merged = replace(merged, track_total=None)
        kept.remove("track_total")
    return merged, tuple(kept)


def retag(path: PathLike, tags: Tags, padding: int = 0, keep_existing: bool = True) -> RetagResult:
    """Write a new ID3v2.3 tag into an MP3 file without touching its audio.

    The new file is written next to the old one and then renamed over it, so
    an interrupted run never leaves a half-written MP3, and it keeps the old
    file's permissions. Any ID3v1 tag at the end of the file is left as it is.

    Args:
        path: the MP3 file.
        tags: the fields to write.
        padding: zero bytes to reserve in the new tag.
        keep_existing: take the fields `tags` leaves as None from the old
            tag (see `merge`). With False the old tag is discarded entirely.

    Raises:
        ID3Error: the file is missing, is not an MP3, or the tag is invalid.
    """
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except FileNotFoundError:
        raise ID3Error(f"file not found: {path}") from None
    except OSError as exc:
        raise ID3Error(f"cannot read {path}: {exc}") from None
    audio = audio_bytes(data)
    if not _looks_like_mpeg(audio):
        raise ID3Error(f"{path} does not look like an MP3 file (no MPEG frame header found)")
    old = read_tag(data)
    dropped_total = None
    if keep_existing:
        given_total = tags.track_total
        tags, kept = merge(tags, old.tags)
        dropped = old.other_frames
        if given_total is None and tags.track_total is None:
            dropped_total = old.tags.track_total
    else:
        kept = ()
        discarded = tuple(
            frame
            for name, frame in _FIELD_FRAMES.items()
            if getattr(old.tags, name) is not None and getattr(tags, name) is None
        )
        dropped = tuple(dict.fromkeys(old.other_frames + discarded))
    tag = build_tag(tags, padding=padding)
    with atomic_open(path, "wb") as handle:
        handle.write(tag)
        handle.write(audio)
    return RetagResult(
        size=len(tag),
        kept=kept,
        dropped=dropped,
        old_tag_complete=old.complete,
        dropped_track_total=dropped_total,
        track=tags.track,
    )


def read_cover(path: PathLike) -> bytes:
    """Read a JPEG or PNG file for use as cover art.

    Raises:
        ID3Error: the file is missing or is not JPEG or PNG.
    """
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as exc:
        raise ID3Error(f"cannot read cover art {path}: {exc}") from None
    try:
        image_mime(data)
    except ID3Error as exc:
        raise ID3Error(f"{os.fspath(path)}: {exc}") from None
    return data

"""Tests for splitter.id3, checked by a separate minimal ID3v2 reader written here.

Pure Python: these run without numpy or any audio package.
"""
import os
import re
import struct
import tempfile
import unittest

from splitter import id3
from splitter.id3 import ID3Error, Tags

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + bytes(range(40))
JPEG = b"\xff\xd8\xff\xe0" + bytes(range(60))
# Two fake MPEG-1 Layer III frame headers with payload: enough to look like an MP3.
AUDIO = (b"\xff\xfb\x90\x64" + bytes(range(256)) * 2) * 2


def independent_read(data):
    """Independent reader: return (frames dict, tag length) for an ID3v2.3 tag at the start of `data`."""
    assert data[:3] == b"ID3", "no tag"
    assert data[3] == 3, "not version 2.3"
    size = 0
    for byte in data[6:10]:
        assert byte < 0x80
        size = (size << 7) | byte
    end = 10 + size
    frames = {}
    position = 10
    while position + 10 <= end and data[position : position + 4] != b"\x00\x00\x00\x00":
        frame_id = data[position : position + 4].decode("ascii")
        (length,) = struct.unpack(">I", data[position + 4 : position + 8])
        payload = data[position + 10 : position + 10 + length]
        if frame_id.startswith("T"):
            encoding, text = payload[0], payload[1:]
            frames[frame_id] = text.decode("latin-1" if encoding == 0 else "utf-16")
        elif frame_id == "APIC":
            assert payload[0] == 0
            mime_end = payload.index(b"\x00", 1)
            mime = payload[1:mime_end].decode("ascii")
            picture_type = payload[mime_end + 1]
            description_end = payload.index(b"\x00", mime_end + 2)
            frames["APIC"] = (mime, picture_type, payload[description_end + 1 :])
        position += 10 + length
    return frames, end


class BuildTagTest(unittest.TestCase):
    def test_round_trip_through_an_independent_reader(self):
        tags = Tags(
            title="Café ☕ Song",
            artist="Northwind Labs Ensemble",
            album="Demo rehearsal",
            track=3,
            track_total=12,
            year=2024,
            genre="Rock",
            cover=PNG,
        )
        frames, length = independent_read(id3.build_tag(tags, padding=64))
        self.assertEqual(frames["TIT2"], "Café ☕ Song")
        self.assertEqual(frames["TPE1"], "Northwind Labs Ensemble")
        self.assertEqual(frames["TALB"], "Demo rehearsal")
        self.assertEqual(frames["TRCK"], "3/12")
        self.assertEqual(frames["TYER"], "2024")
        self.assertEqual(frames["TCON"], "Rock")
        self.assertEqual(frames["APIC"], ("image/png", 3, PNG))
        self.assertGreater(length, 64)

    def test_only_given_fields_are_written(self):
        frames, _ = independent_read(id3.build_tag(Tags(title="Only a title")))
        self.assertEqual(frames, {"TIT2": "Only a title"})

    def test_latin1_text_uses_the_compact_encoding(self):
        tag = id3.build_tag(Tags(title="Plain"))
        self.assertEqual(tag[20], 0)  # encoding byte of the first frame

    def test_jpeg_cover(self):
        frames, _ = independent_read(id3.build_tag(Tags(cover=JPEG)))
        self.assertEqual(frames["APIC"][0], "image/jpeg")

    def test_syncsafe(self):
        for value in (0, 1, 127, 128, 255, 2**21 + 5, 2**28 - 1):
            self.assertEqual(id3.unsyncsafe(id3.syncsafe(value)), value)
        with self.assertRaises(ID3Error):
            id3.syncsafe(2**28)
        with self.assertRaises(ID3Error):
            id3.unsyncsafe(b"\x00\x80\x00\x00")

    def test_invalid_fields_are_rejected(self):
        for tags in (
            Tags(track=0),
            Tags(track=True),
            Tags(track=2, track_total=1),
            Tags(track_total=5),
            Tags(year=24),
            Tags(title=5),
            Tags(cover=b"GIF89a..."),
        ):
            with self.subTest(tags=tags):
                with self.assertRaises(ID3Error):
                    id3.build_tag(tags)

    def test_cover_file_errors_name_the_file(self):
        with tempfile.TemporaryDirectory() as folder:
            notes = os.path.join(folder, "notes.txt")
            with open(notes, "w", encoding="utf-8") as handle:
                handle.write("not an image")
            with self.assertRaisesRegex(ID3Error, "^" + re.escape(notes) + ": cover art must be a JPEG or PNG image$"):
                id3.read_cover(notes)
            missing = os.path.join(folder, "missing.png")
            with self.assertRaisesRegex(ID3Error, "cannot read cover art " + re.escape(missing)):
                id3.read_cover(missing)
            with open(os.path.join(folder, "cover.png"), "wb") as handle:
                handle.write(PNG)
            self.assertEqual(id3.read_cover(os.path.join(folder, "cover.png")), PNG)


def _frame(frame_id, payload, flags=b"\x00\x00", syncsafe_size=False):
    size = id3.syncsafe(len(payload)) if syncsafe_size else struct.pack(">I", len(payload))
    return frame_id.encode("ascii") + size + flags + payload


def _tag(version, frames, flags=0):
    body = b"".join(frames)
    return b"ID3" + bytes((version, 0, flags)) + id3.syncsafe(len(body)) + body


class ReadOldTagTest(unittest.TestCase):
    def test_version_2_4_with_utf8_and_a_recording_date(self):
        tag = _tag(4, [
            _frame("TIT2", b"\x03Caf\xc3\xa9\x00", syncsafe_size=True),
            _frame("TPE1", b"\x03Jordan Rivera\x00Priya Nair", syncsafe_size=True),
            _frame("TDRC", b"\x032019-05-04", syncsafe_size=True),
            _frame("COMM", b"\x00engcomment", syncsafe_size=True),
        ])
        old = id3.read_tag(tag + AUDIO)
        self.assertEqual(old.tags.title, "Café")
        self.assertEqual(old.tags.artist, "Jordan Rivera")  # the first of several values
        self.assertEqual(old.tags.year, 2019)
        self.assertEqual(old.other_frames, ("COMM",))
        self.assertTrue(old.complete)

    def test_unsynchronised_tag_and_utf16_cover_description(self):
        apic = b"\x01image/jpeg\x00\x03" + "cover".encode("utf-16") + b"\x00\x00" + JPEG
        body = _frame("APIC", apic) + _frame("TALB", b"\x01" + "Démo".encode("utf-16"))
        unsynchronised = body.replace(b"\xff", b"\xff\x00")
        data = b"ID3\x03\x00\x80" + id3.syncsafe(len(unsynchronised)) + unsynchronised
        old = id3.read_tag(data)
        self.assertEqual(old.tags.cover, JPEG)
        self.assertEqual(old.tags.album, "Démo")

    def test_frames_that_cannot_be_read_are_reported(self):
        tag = _tag(3, [
            _frame("TIT2", b"\x00compressed?", flags=b"\x00\x80"),
            _frame("TRCK", b"\x00seven"),
            _frame("APIC", b"\x00image/png\x00\x04\x00" + PNG),  # a back cover, not a front one
            _frame("TALB", b"\x00Kept"),
        ])
        old = id3.read_tag(tag)
        self.assertEqual(old.tags, Tags(album="Kept"))
        self.assertEqual(old.other_frames, ("TIT2", "APIC", "TRCK"))
        # A track number too long to be real is dropped without being parsed.
        old = id3.read_tag(_tag(3, [_frame("TRCK", b"\x00" + b"7" * 100_000)]))
        self.assertEqual((old.tags, old.other_frames), (Tags(), ("TRCK",)))
        old = id3.read_tag(_tag(3, [_frame("TRCK", b"\x00" + b"3/" + b"9" * 100_000)]))
        self.assertEqual((old.tags, old.other_frames), (Tags(track=3), ()))
        # A second tag after the first is named, since retagging replaces both.
        old = id3.read_tag(_tag(3, [_frame("TALB", b"\x00Kept")]) + _tag(3, [_frame("COMM", b"\x00x")]))
        self.assertEqual((old.tags, old.other_frames), (Tags(album="Kept"), ("second ID3 tag",)))

    def test_damaged_or_unsupported_tags(self):
        damaged = _tag(3, [_frame("TALB", b"\x00Kept"), b"TIT2\x00\x00\x10\x00\x00\x00short"])
        old = id3.read_tag(damaged)
        self.assertEqual(old.tags.album, "Kept")
        self.assertFalse(old.complete)
        old = id3.read_tag(b"ID3\x02\x00\x00\x00\x00\x00\x10" + b"TT2\x00\x00\x04\x00old" + b"\x00" * 6)
        self.assertEqual((old.tags, old.complete), (Tags(), False))
        self.assertEqual(id3.read_tag(AUDIO), id3.OldTag(Tags(), (), True))


class RetagTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.folder.name, "song.mp3")

    def tearDown(self):
        self.folder.cleanup()

    def _write(self, data):
        with open(self.path, "wb") as handle:
            handle.write(data)

    def _read(self):
        with open(self.path, "rb") as handle:
            return handle.read()

    def test_retag_leaves_audio_bytes_identical(self):
        old_tag = id3.build_tag(Tags(title="Old title", album="Old"), padding=100)
        id3v1 = b"TAG" + b"x" * 125
        self._write(old_tag + AUDIO + id3v1)
        os.chmod(self.path, 0o644)
        result = id3.retag(self.path, Tags(title="New title", track=1), keep_existing=False)
        data = self._read()
        frames, length = independent_read(data)
        self.assertEqual(frames, {"TIT2": "New title", "TRCK": "1"})
        self.assertEqual(result.dropped, ("TALB",))  # the old album is reported, not lost silently
        self.assertEqual(result.size, length)
        self.assertEqual(data[length:], AUDIO + id3v1)
        self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o644)
        self.assertEqual(os.listdir(self.folder.name), ["song.mp3"])  # no temporary files left
        # Set-user-ID and sticky bits are not copied to the new file.
        os.chmod(self.path, 0o1755 | 0o4000)
        id3.retag(self.path, Tags(title="Again"))
        self.assertEqual(os.stat(self.path).st_mode & 0o7777, 0o755)
        # A symbolic link is replaced by a file with the default mode, not its target's mode.
        target = os.path.join(self.folder.name, "target.mp3")
        os.replace(self.path, target)
        os.chmod(target, 0o777)
        os.symlink(target, self.path)
        id3.retag(self.path, Tags(title="Linked"))
        mask = os.umask(0)
        os.umask(mask)
        self.assertFalse(os.path.islink(self.path))
        self.assertEqual(os.stat(self.path).st_mode & 0o7777, 0o666 & ~mask)
        self.assertEqual(os.stat(target).st_mode & 0o7777, 0o777)

    def test_fields_not_given_are_kept_from_the_old_tag(self):
        old = Tags(title="Old", artist="Dana Kim", album="Demo", track=3, track_total=12,
                   year=2021, genre="Rock", cover=JPEG)
        self._write(id3.build_tag(old) + AUDIO)
        result = id3.retag(self.path, Tags(title="New"))
        frames, length = independent_read(self._read())
        self.assertEqual(frames["TIT2"], "New")
        self.assertEqual(frames["TPE1"], "Dana Kim")
        self.assertEqual(frames["TRCK"], "3/12")
        self.assertEqual(frames["TYER"], "2021")
        self.assertEqual(frames["APIC"], ("image/jpeg", 3, JPEG))
        self.assertEqual(
            result.kept, ("artist", "album", "track", "track_total", "year", "genre", "cover")
        )
        self.assertEqual(result.dropped, ())
        self.assertEqual(self._read()[length:], AUDIO)

    def test_old_track_total_is_dropped_when_the_new_track_passes_it(self):
        self._write(id3.build_tag(Tags(track=3, track_total=12)) + AUDIO)
        result = id3.retag(self.path, Tags(track=13))
        frames, _ = independent_read(self._read())
        self.assertEqual(frames["TRCK"], "13")
        self.assertNotIn("track_total", result.kept)

    def test_untagged_file_and_repeated_retags(self):
        self._write(AUDIO)
        for title in ("One", "Two", "Three"):
            id3.retag(self.path, Tags(title=title))
        data = self._read()
        frames, length = independent_read(data)
        self.assertEqual(frames["TIT2"], "Three")
        self.assertEqual(data[length:], AUDIO)

    def test_version_2_4_tag_with_footer_is_replaced(self):
        body = b"TIT2" + b"\x00\x00\x00\x04" + b"\x00\x00" + b"\x03old"
        header = b"ID3\x04\x00\x10" + id3.syncsafe(len(body))
        footer = b"3DI\x04\x00\x10" + id3.syncsafe(len(body))
        self._write(header + body + footer + AUDIO)
        id3.retag(self.path, Tags(title="New"))
        data = self._read()
        _, length = independent_read(data)
        self.assertEqual(data[length:], AUDIO)

    def test_a_file_that_is_not_mp3_is_left_alone(self):
        # PCM data often contains bytes that look like an MPEG sync word; only the start counts.
        wav = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 200 + b"\xff\xfb\x90\x64" * 50
        for data in (wav, b"fLaC" + AUDIO, b"\x00" * 64 + b"\xff\xff\xff\xff"):
            with self.subTest(start=data[:4]):
                self._write(data)
                with self.assertRaisesRegex(ID3Error, "does not look like an MP3"):
                    id3.retag(self.path, Tags(title="x"))
                self.assertEqual(self._read(), data)

    def test_mpeg_header_check(self):
        self.assertTrue(id3.is_mpeg_header(b"\xff\xfb\x90\x64"))  # MPEG-1 Layer III, 128 kbit/s
        self.assertTrue(id3.is_mpeg_header(b"\xff\xf3\x48\xc4"))  # MPEG-2 Layer III
        self.assertFalse(id3.is_mpeg_header(b"\xff\xfb\xf0\x64"))  # bitrate index 15 is reserved
        self.assertFalse(id3.is_mpeg_header(b"\xff\xfb\x9c\x64"))  # sample-rate index 3 is reserved
        self.assertFalse(id3.is_mpeg_header(b"\xff\xe9\x90\x64"))  # layer 0 is reserved
        self.assertFalse(id3.is_mpeg_header(b"RIFF"))

    def test_leading_zero_padding_is_accepted(self):
        self._write(b"\x00" * 32 + AUDIO)
        id3.retag(self.path, Tags(title="Padded"))
        data = self._read()
        _, length = independent_read(data)
        self.assertEqual(data[length:], b"\x00" * 32 + AUDIO)

    def test_damaged_tag_and_missing_file(self):
        self._write(b"ID3\x03\x00\x00\x00\x00\x7f\x7f" + AUDIO)  # claims 16 KiB
        with self.assertRaisesRegex(ID3Error, "longer than the file"):
            id3.retag(self.path, Tags(title="x"))
        with self.assertRaisesRegex(ID3Error, "not found"):
            id3.retag(os.path.join(self.folder.name, "missing.mp3"), Tags(title="x"))


if __name__ == "__main__":
    unittest.main()

"""Tools that help split a long rehearsal or live recording into songs."""

__version__ = "1.1.0"


class SplitterError(Exception):
    """A problem the user can fix: a bad file, a bad argument or a bad cuts file.

    The command line prints the message of this error and exits with status 2,
    without a traceback.
    """


def plural(count: int, word: str, words: str = "") -> str:
    """'1 song', '2 songs'; `words` gives an irregular plural ('stretches')."""
    return f"{count} {word if count == 1 else (words or word + 's')}"

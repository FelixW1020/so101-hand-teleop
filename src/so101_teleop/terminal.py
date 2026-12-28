"""Talking to the person at the terminal."""

from __future__ import annotations


def tell(words: str = "") -> None:
    """print, except that a terminal which has been closed is no reason to stop halfway (say, with the arm in the air)."""
    try:
        print(words, flush=True)
    except (OSError, ValueError):
        pass


def ask(words: str) -> str:
    """input, except that the question is sure to be seen. input() itself writes it to the C library's stderr, which
    is where MediaPipe's messages go and is silenced (cli.quiet_native_logs)."""
    print(words, end="", flush=True)
    return input()

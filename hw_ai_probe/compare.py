"""Compares the answer of a program with the expected one, standard library only, and says how close they are, in % (ADR-0030).
  exact  the same bytes (no similarity: they are the same or not)
  text   the characters, with any run of spaces and line endings counted as one space
  words  the words in order, without case or punctuation: 100% minus the word error rate (a transcription)
similarity = 100 × (1 − edit distance ÷ the longer of the two). It knows no task: what these do not fit (an image, a voice) is
compared by a program of the caller (custom.py, checker)."""
import hashlib, os, unicodedata

from hw_ai_probe.console import Error

METHODS = ('exact', 'text', 'words')
EXCERPT_SIZE = 40            # characters shown of each side where a mismatch starts
MAX_TABLE = 10 ** 10         # items of one answer × items of the other: past it (100 thousand characters each: some seconds) the time grows with the square
DECIMALS = 9                 # of a similarity: far below what is shown, and enough to drop the noise of a floating-point division


class TooLong(Exception):
    """the two answers are too long to compare"""


def edit_distance(a, b):
    """how many insertions, removals and swaps of one item turn a into b (strings or lists). One bit per item of a (Myers 1999, Hyyrö
    2003): two texts of 100 thousand characters take seconds, where the usual table would take hours"""
    if not a or not b: return len(a) or len(b)
    if len(a) > len(b): a, b = b, a                          # the distance is the same, and the bits are of the shorter one
    where = {}
    for i, x in enumerate(a): where[x] = where.get(x, 0) | 1 << i
    full, top = (1 << len(a)) - 1, 1 << (len(a) - 1)
    plus, minus, distance = full, 0, len(a)                  # the vertical steps of the table: +1 and -1
    for x in b:
        same = where.get(x, 0)
        vertical, diagonal = same | minus, (((same & plus) + plus) ^ plus) | same
        up, down = minus | (~(diagonal | plus) & full), plus & diagonal
        if up & top: distance += 1
        elif down & top: distance -= 1
        up, down = up << 1 | 1, down << 1
        plus, minus = (down | ~(vertical | up)) & full, up & vertical & full
    return distance


def _items(method, text):
    """what is compared: the characters (text) or the words (words)"""
    if method == 'words':                                    # a combining mark (M) is part of the word: in many scripts it is the vowel
        text = unicodedata.normalize('NFKC', text).casefold()
        return ''.join(c if c.isalnum() or unicodedata.category(c)[0] == 'M' else ' ' for c in text).split()
    return ' '.join(unicodedata.normalize('NFC', text).split())


def _excerpt(method, items, start):
    return repr((' '.join(items[start:start + EXCERPT_SIZE]) if method == 'words' else items[start:])[:EXCERPT_SIZE])


def check_expected(method, expected):
    """raises Error when the expected answer (bytes) would check nothing or cannot be read by the method"""
    try: empty = not (expected if method == 'exact' else _items(method, expected.decode('utf-8-sig')))
    except UnicodeDecodeError:
        raise Error('the expected answer is not UTF-8 text', 'save it as UTF-8, or compare the bytes: --compare exact') from None
    if empty: raise Error('the expected answer is empty: any program that answers nothing would pass', 'pass a file with the right answer: --expected <file>')


def similarity(method, answer, expected):
    """(similarity in %, not rounded; where they start to differ, None when they do not) of two answers in bytes; exact gives 100 or 0. Raises TooLong past
    MAX_TABLE"""
    if method == 'exact':
        same = hashlib.sha256(answer).digest() == hashlib.sha256(expected).digest()
        return (100.0, None) if same else (0.0, f'{len(answer)} bytes, expected {len(expected)}')
    a, b = (_items(method, x.decode('utf-8-sig', errors='replace')) for x in (answer, expected))
    if a == b: return 100.0, None
    if len(a) * len(b) > MAX_TABLE: raise TooLong(f'the answers are too long to compare by {method}: {len(a)} and {len(b)} items')
    start, longest = len(os.path.commonprefix([a, b])), max(len(a), len(b))
    return round(100 * (longest - edit_distance(a, b)) / longest, DECIMALS), f'expected {_excerpt(method, b, start)}, got {_excerpt(method, a, start)}'

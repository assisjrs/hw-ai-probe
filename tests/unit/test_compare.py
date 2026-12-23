"""How the answer of a program is compared with the expected one (compare.py)."""
import random

import pytest

from hw_ai_probe import compare
from hw_ai_probe.console import Error


def _slow_distance(a, b):
    """the textbook dynamic programming, to check the fast one against"""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row = row, [i]
        for j, y in enumerate(b, 1): row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (x != y)))
    return row[-1]


def test_the_edit_distance_is_the_textbook_one():
    """protects every similarity: a slip in the bit arithmetic gives a plausible, wrong number"""
    rnd = random.Random(7)
    for _ in range(400):
        a, b = (''.join(rnd.choice('abc') for _ in range(rnd.randrange(0, 90))) for _ in range(2))
        assert compare.edit_distance(a, b) == _slow_distance(a, b), (a, b)


def test_text_ignores_only_the_spacing():
    """print() adds a line ending that the expected file may not have; a different letter or case still counts"""
    assert compare.similarity('text', b'one  two\r\n', 'one two'.encode())[0] == 100
    assert compare.similarity('text', b'One two', b'one two')[0] < 100
    assert compare.similarity('text', b'abcd', b'abcx')[0] == 75


def test_words_ignore_case_and_punctuation_and_count_whole_words():
    assert compare.similarity('words', 'Olá, mundo! Tudo bem?'.encode(), 'olá mundo tudo bem'.encode())[0] == 100
    assert compare.similarity('words', b'one two three five', b'one two three four')[0] == 75


def test_the_same_letter_written_in_two_unicode_forms_is_the_same():
    assert compare.similarity('text', 'cafe\u0301'.encode(), 'café'.encode())[0] == 100


def test_a_mismatch_shows_where_it_starts():
    """a similarity alone does not say what went wrong"""
    where = compare.similarity('text', b'the cat sat', b'the dog sat')[1]
    assert "'dog sat'" in where and "'cat sat'" in where


def test_an_answer_that_is_not_text_does_not_match_and_does_not_raise():
    assert compare.similarity('text', b'\xff\xfe\x00', b'one')[0] == 0


@pytest.mark.parametrize('method, expected, word', [('text', b' \n', 'empty'), ('words', b'...', 'empty'), ('exact', b'', 'empty'),
                                                    ('text', b'\xff\xfe\x00\x01', 'UTF-8')])
def test_an_expected_answer_that_would_check_nothing_is_refused(method, expected, word):
    """an empty expected file would approve a program that prints nothing"""
    with pytest.raises(Error) as e: compare.check_expected(method, expected)
    assert word in e.value.message and e.value.hint


@pytest.mark.parametrize('a, b', [('काला', 'कीली'), ('ปี', 'ปู')])
def test_words_keep_the_vowel_signs(a, b):
    """in Hindi and Thai a vowel may be a combining mark: dropped as punctuation, two different words were the same"""
    assert compare.similarity('words', a.encode(), b.encode())[0] < 100


def test_a_similarity_right_at_the_minimum_is_not_lost_in_rounding():
    """100 * (1 - 4/5) is 19.999999999999996: a 20% minimum refused it"""
    for longest in range(1, 101):
        for distance in range(longest):
            exact = 100 * (longest - distance) / longest
            got = compare.similarity('text', b'a' * (longest - distance) + b'b' * distance, b'a' * longest)[0]
            assert got == pytest.approx(exact, abs=1e-9) and (exact % 1 or got == exact), (distance, longest)


def test_a_huge_answer_ends_fast():
    """a program that printed 2 MB of log took half a minute to compare with two letters"""
    import time
    t = time.time(); assert compare.similarity('text', b'log ' * 500000, b'ok')[0] < 1
    assert time.time() - t < 8


def test_two_texts_too_long_to_compare_say_so():
    with pytest.raises(compare.TooLong): compare.similarity('text', b'a' * 2_000_000, b'b' * 2_000_000)

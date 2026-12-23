"""The lines a copy of the concurrency job obeys before it starts (the helper its scripts load by path)."""
import io, json

from hw_ai_probe.inventory.backends import _load_steps


def run(lines, pieces=1):
    kept, out = [pieces], []
    def add(count): kept[0] += count
    started = _load_steps.wait_for_start(add, lambda: kept[0], 16, lines=io.StringIO(lines), say=out.append)
    return started, kept[0], [json.loads(o) for o in out]


def test_it_says_what_it_keeps_and_starts_at_go():
    assert run('go\n', pieces=3) == (True, 3, [{'ready': True, 'pieces': 3, 'piece_mb': 16}])


def test_it_keeps_more_when_told_and_says_so_each_time():
    started, kept, said = run('add 4\nadd 2\ngo\n')
    assert started and kept == 7 and [s['pieces'] for s in said] == [1, 5, 7]


def test_an_input_that_ends_is_not_a_start():
    """the program that opened the copy is gone: running the load would leave a chip busy for nobody"""
    assert run('add 1\n')[0] is False and run('')[0] is False

"""The lines a copy of the concurrency job obeys before it starts. Not a plugin of the inventory (a leading '_'): the job scripts load it
by its path, in the Python of their runtime; standard library only (ADR-0026). hw_ai_probe/chips.py (Job) writes these lines."""
import json, sys

START = 'go'                     # start the load
ADD = 'add'                      # 'add N': keep N more pieces, then say ready again


def wait_for_start(add, kept, piece_mb, lines=None, say=None):
    """says {"ready": true, "pieces": kept(), "piece_mb"} and obeys each line until the start: after 'add N', add(N) and ready again.
    Returns False when the input ends before the start (who opened the job is gone). piece_mb: the size of the numbers of one piece"""
    lines = sys.stdin if lines is None else lines
    say = say or (lambda text: print(text, flush=True))
    while True:
        say(json.dumps({'ready': True, 'pieces': kept(), 'piece_mb': piece_mb}))
        line = lines.readline()
        if not line: return False
        words = line.split()
        if words == [START]: return True
        if len(words) == 2 and words[0] == ADD and words[1].isdigit(): add(int(words[1]))

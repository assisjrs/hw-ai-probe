"""The files of the repository as git sees them, for the guards that check every file of the project. git is the source because
.gitignore already says what is not the project (.venv, build/, dist/): a folder walk would need a second copy of those rules."""
import os, shutil, subprocess

import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def repo_files(root=ROOT):
    """paths relative to root, with '/', of the files in the index plus the new ones that .gitignore does not exclude (what the next
    push would publish), as long as they are still on disk. -z: names separated by NUL and never quoted (without it, a name with
    accents comes as "decis\\303\\243o.md"). Without git, or outside a repository, the calling test is skipped with the reason: an
    empty list would let the guard pass without checking anything."""
    git = shutil.which('git')
    if not git: pytest.skip('git not found on PATH: install git to run the guards that walk the repository files')
    r = subprocess.run([git, '-C', root, 'ls-files', '-z', '--cached', '--others', '--exclude-standard'], capture_output=True)
    if r.returncode != 0: pytest.skip('the folder is not a git repository: these guards check the files of a clone')
    names = dict.fromkeys(p for p in r.stdout.decode('utf-8').split('\0') if p)          # a conflicted file appears once per stage
    return [p for p in names if os.path.isfile(os.path.join(root, *p.split('/')))]

# How to contribute

The rules for changing the code (for people and for AI agents) all live in [AGENTS.md](AGENTS.md); read it before you start.
When something is not covered there, ask in the issue or the PR instead of guessing.

**Tests.** From the repository root, `python -m pytest tests -q -p no:cacheprovider` runs everything, in this order: guards, unit
and integration. All new code starts from a test that fails first (TDD); read the results before opening the PR.
To check an installed version, without a clone, download
[smoke.py](https://raw.githubusercontent.com/assisjrs/hw-ai-probe/main/tests/smoke/smoke.py) and run `python smoke.py`: a
smoke test that uses only the installed package and ends with a summary to paste in an issue.

**Branches and pull requests.** One branch per change, created from the updated `main` and named in English by its kind
(`fix/…`, `feat/…`, `docs/…`). `main` takes no direct commit: a change reaches it only through a PR with CI green.

**Mutants.** `python tests/mutants/mutants.py [text]` breaks the code on purpose, in a temporary copy, and tells which mistakes the tests notice;
run it for the files you changed.

**Commits.** Messages that say technically what changed and why, written after reading the test results. One change per commit
and no personal data or secrets in the files: before committing, review the diff and the message (there is no test for this;
AGENTS.md lists what to look for).

**CHANGELOG.** What a user of the library notices (feature, behaviour, output field, fix, removal) goes under "Unreleased" in
[CHANGELOG.md](CHANGELOG.md), in the same change. Tests, CI and internal refactors stay out.

**ADR.** An architectural decision becomes a new ADR in `docs/adr/`, from `0000-modelo.md`, with the index updated; an accepted
ADR is not rewritten, a new one supersedes it. The code points to it (`ADR-0007`) instead of telling the story.

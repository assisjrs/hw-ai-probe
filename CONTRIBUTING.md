# How to contribute

The rules for changing the code (for people and for AI agents) all live in [AGENTS.md](AGENTS.md); read it before you start.
When something is not covered there, ask in the issue or the PR instead of guessing.

**Tests.** From the repository root, `python -m pytest tests -q -p no:cacheprovider` runs everything, in this order: guards, unit
and integration. All new code starts from a test that fails first (TDD); read the results before opening the PR.

**Commits.** Messages that say technically what changed and why, written after reading the test results. One change per commit
and no personal data or secrets in the files: before committing, review the diff and the message (there is no test for this;
AGENTS.md lists what to look for).

**CHANGELOG.** What a user of the library notices (feature, behaviour, output field, fix, removal) goes under "Não lançado" in
[CHANGELOG.md](CHANGELOG.md), in the same change. Tests, CI and internal refactors stay out.

**ADR.** An architectural decision becomes a new ADR in `docs/adr/`, from `0000-modelo.md`, with the index updated; an accepted
ADR is not rewritten, a new one supersedes it. The code points to it (`ADR-0007`) instead of telling the story.

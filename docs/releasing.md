# Releasing a version

Read this before preparing or publishing a version; the other rules are in [AGENTS.md](../AGENTS.md). Publishing requires explicit
authorization.

## Prepare the version (the PR)
- In `CHANGELOG.md`, rename "Unreleased" to `[X.Y.Z] - YYYY-MM-DD`, open a new empty "Unreleased" and update the links at the end of
  the file.
- Set `VERSION` (`hw_ai_probe/__init__.py`) to the same number, so a clone answers the version it is at.
- `hw_ai_probe/smoke.py` gets checks (`@promise`) that what the version adds works, as far as it can be seen from outside. The checks
  of the older versions stay, so that what worked keeps working (ADR-0032). A promise leaves `smoke.py` only when the version removes
  or breaks on purpose what it promised, in the same change, and the CHANGELOG says why.
- The smoke test ships in the package, runs on each version installed and serves any machine (ADR-0045): a check finds the chips at
  run time, names no brand and no path, is SKIP with the reason for what the machine does not have, passes with a CPU only on Windows
  and on Linux, uses no network and leaves nothing behind.
- The PR title is `Version X.Y.Z: <main novelty>`. People who want to download the project may read this PR, so its description opens
  with a "What's new" section in plain language: what is new for whoever uses the library, how to install or update it
  (`pip install -U hw-ai-probe`, once published), whether something breaks, and the link to the CHANGELOG. The sections of the PR
  template come after it.

## Rehearse and publish
- A GitHub Release publishes the version; its tag is `vX.Y.Z`; publishing uses the tag, never a branch. A pre-release with `vX.Y.ZrcN` is a TestPyPI rehearsal.
- The notes of the Release are one line on how to install or update (`pip install -U hw-ai-probe`) followed by the CHANGELOG section of
  that version.
- The published number comes from the tag: `.github/workflows/publish.yml` writes it into `VERSION` before building, whatever the file
  says. It publishes only when the repository variable `PUBLISH_PYPI` is `true` and the suite passes.
- Every version goes through TestPyPI first: the smoke test runs on what was installed from there, and only then the same files go to
  PyPI, where it runs again.
- If a job fails, use "Re-run failed jobs", which keeps the files. A version that is on TestPyPI with other content needs a new number.
- macOS does not block a release. Before the tag, its job gets up to three tries on the commit of `main` to be published. If it passes, go on; if no runner
  came, publishing without it requires explicit authorization; if the code failed, stop. A rehearsal does not wait for it.

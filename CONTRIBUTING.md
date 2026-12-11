# How we work on nooa-amr-agent

Several engineers change this repository at the same time: Jordan, his Claude Code
sessions, Antigravity, and the agent harness (DeepSeek, on MIC-743). These rules keep
them from overwriting each other. Jordan decided them on 2026-12-11.

## Two rules for everyone

1. **Each engineer has its own working directory.** Never edit, commit or stash
   files in another engineer's directory, and never commit changes you did not make.
   If you find uncommitted changes that are not yours, leave them and tell Jordan.
2. **The robot only runs committed code.** Sync MIC-732 from a checkout with no
   uncommitted changes to tracked files, and write the commit you synced to
   `~/nooa-lab/DEPLOYED_COMMIT` on MIC-732, so anyone can tell what the robot runs.

| Engineer | Working directory | Branches |
| --- | --- | --- |
| Jordan and the Claude Code session "AMR 新應用規劃" | `/Users/jordan/Desktop/nooa-lab` (on `main`) | `main` |
| Antigravity | `/Users/jordan/Desktop/nooa-antigravity` (a worktree) | `antigravity/<topic>` |
| Another Claude Code session | `/Users/jordan/Desktop/nooa-claude-<name>` (a worktree) | `claude/<topic>` |
| Agent harness | its own per-ticket workspace on MIC-743 | `agent-harness/<id>` |

Create a worktree once, from the main checkout:

```sh
cd /Users/jordan/Desktop/nooa-lab
git worktree add ../nooa-antigravity -b antigravity/work jordan0615/main
cd ../nooa-antigravity && uv sync
```

## Two lanes

### Fast lane: everyday fixes and tuning

For Jordan's quick iterations (many a day). Nobody waits for CI.

1. Run the fast check (about 2.5 minutes) or, for a one-line change, at least the
   test that covers it:
   `uv run --with-requirements foundation/tools.txt python -B -m foundation.check`
2. Commit only your own changes, then put them on top of the latest `main`:
   `git fetch jordan0615 && git rebase jordan0615/main`
   Resolve any conflict, then rerun the check if the rebase touched your files.
3. Push. From the main checkout: `git push jordan0615 main`. From a worktree branch:
   `git push jordan0615 HEAD:main`. Git refuses the push if `main` moved meanwhile;
   go back to step 2.
4. CI checks `main` after the push (ruff and mypy) and runs every test each night.
   If it turns red, the next commit fixes it.

### Pull request lane: the agent harness and bigger changes

1. Branch from the latest `main`, commit, push the branch, open a pull request to `main`.
2. CI runs the full check (ruff, mypy and every offline test, about 20 minutes).
3. Jordan reviews and merges. Nobody else merges, and the harness never does.
4. If the pull request conflicts with `main`, its author rebases it and pushes again.
   The harness does not resolve conflicts: the ticket is closed and reopened on the
   new `main`.

## The foundation check

`foundation/check.py` holds the rules every change must pass: ruff, a mypy ratchet
(no file may gain type errors; `foundation/mypy-baseline.json`) and the offline tests
against `robot/fake_rosbridge.py`. `harness-foundation.json` protects it, the CI
workflow, these rule files, the dependency files, the dotfiles and the shell scripts:
agents never change them. Only Jordan does.

| Command | Runs | Where |
| --- | --- | --- |
| `foundation.check --quick` | ruff, mypy | CI on every push to `main` |
| `foundation.check` | ruff, mypy, 14 fast tests | before a fast-lane push; every harness task |
| `foundation.check --full` | ruff, mypy, every `robot/test/test_*.py` | CI on pull requests and nightly |

The mypy baseline is recorded on Linux (the CI runner and MIC-743). On macOS some
dependencies differ, so trust the Linux result. After fixing type errors, Jordan can
lower the baseline with `foundation.check --update-baseline`.

GitHub gives this private repository 2,000 free CI minutes a month, which is why a
push to `main` only runs the quick check and the tests run nightly.

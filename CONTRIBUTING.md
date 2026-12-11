# How we work on nooa-amr-agent

Several engineers change this repository at the same time: Jordan, his Claude Code
sessions, Antigravity, and the agent harness (DeepSeek, on MIC-743). These rules keep
them from overwriting each other. Jordan decided them on 2026-12-11.

## Two rules for everyone

1. **One agent at a time in `/Users/jordan/Desktop/nooa-lab`, each on its own branch.**
   Jordan does not run Claude Code and Antigravity at the same time, so they share this
   directory. Before you finish, commit your work or leave the directory as you found it.
   Never commit, stash or discard changes you did not make; if you find uncommitted
   changes that are not yours, leave them and tell Jordan. (If two agents ever do run at
   the same time, the second one needs its own `git worktree`, because one directory can
   only have one branch checked out.)
2. **The robot only runs committed code.** Sync MIC-732 from a checkout with no
   uncommitted changes to tracked files, and write the commit you synced to
   `~/nooa-lab/DEPLOYED_COMMIT` on MIC-732, so anyone can tell what the robot runs.

| Engineer | Working directory | Branches |
| --- | --- | --- |
| Jordan, Claude Code, Antigravity (one at a time) | `/Users/jordan/Desktop/nooa-lab` | `main`, or `claude/<topic>` / `antigravity/<topic>` for a pull request |
| Agent harness | its own per-ticket workspace on MIC-743 | `agent-harness/<id>` |

## Two lanes

### Fast lane: everyday fixes and tuning

For Jordan's quick iterations (many a day). Nobody waits for CI.

1. Run the fast check (about 2.5 minutes) or, for a one-line change, at least the
   test that covers it:
   `uv run --with-requirements foundation/tools.txt python -B -m foundation.check`
2. Commit only your own changes, then put them on top of the latest `main`:
   `git fetch jordan0615 && git rebase jordan0615/main`
   Resolve any conflict, then rerun the check if the rebase touched your files.
3. Push: `git push jordan0615 main`. Git refuses the push if `main` moved meanwhile;
   go back to step 2.
4. CI checks `main` after the push (ruff and mypy). If it turns red, the next commit
   fixes it.

### Pull request lane: the agent harness and bigger changes

1. Branch from the latest `main`, commit, push the branch, open a pull request to `main`.
2. Before opening it, run the same foundation check as the fast lane. The harness runs
   it on MIC-743 for every task, together with the task's acceptance tests and an
   independent review. GitHub CI does not gate pull requests.
3. Jordan reviews and merges; before merging, he can pull the branch and run the check
   on top of the latest `main`. Nobody else merges, and the harness never does.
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
| `foundation.check` | ruff, mypy, 14 fast tests | before every push and pull request; every harness task |
| `foundation.check --full` | ruff, mypy, every `robot/test/test_*.py` | by hand: locally, or "Run workflow" in the Actions tab |

The mypy baseline is recorded on Linux (the CI runner and MIC-743). On macOS some
dependencies differ, so trust the Linux result. After fixing type errors, Jordan can
lower the baseline with `foundation.check --update-baseline`.

GitHub gives this private repository 2,000 free CI minutes a month, so CI only runs the
quick check on pushes to `main` (Jordan, 2026-12-11). Some slow tests depend on machine
speed (`test_mapping_agent` fails on GitHub's runners), which is another reason the full
suite is not a gate.

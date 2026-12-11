# Rules for agents in nooa-amr-agent

Read CONTRIBUTING.md before changing anything. The short version:

- Only one agent works in this directory at a time. Never commit, stash or discard
  changes you did not make; if you find someone else's uncommitted changes, leave them
  and tell Jordan. Commit your own work before you finish.
- Commit only your own changes, with tests for what you changed. Before you push, run
  `uv run --with-requirements foundation/tools.txt python -B -m foundation.check`
  and rebase onto the latest `main`.
- Fast lane (Jordan's everyday fixes): push to `main` once the check passes and the
  rebase is clean. Pull request lane (bigger changes): push a branch and open a pull
  request; only Jordan merges.
- Never change `foundation/`, `.github/`, `harness-foundation.json`, `AGENTS.md`,
  `CLAUDE.md`, `CONTRIBUTING.md`, `pyproject.toml`, `uv.lock` or `.python-version`
  unless Jordan asks for that exact change. Fix the code, never the check.
- The robot (MIC-732) runs committed code only, and only Jordan decides when to sync it.
- Agent harness tasks: the harness creates the branch and the pull request. Edit only
  the files your task allows and run the foundation check it gives you.

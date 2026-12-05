# Project Instructions

## Stack and entry points

- `skill-router` is a local-first Claude Code plugin. Use Python 3.12 to match CI. Runtime code is mostly Python standard library, with Bash and `jq` for hook glue. There is no package build or database migration step.
- `hooks/hooks.json` wires plugin events. `scripts/router.py` handles prompt routing and `scripts/iron_rule_hook.py` handles enforcement. `scripts/install_hooks.py` is for legacy installs; do not install both sets of hooks.
- `scripts/build_catalog.py` inventories skills, `scripts/build_index.py` builds the routing index, and `scripts/index_match.py` ranks installed skills. `scripts/startup_maintenance.py` handles fingerprinted local rebuilds.
- `mcp/server.py` is a separate, read-only stdio JSON-RPC entry point. Keep stdout reserved for protocol replies and preserve the distinction between protocol errors and tool errors.
- `scripts/cli.py` exposes local commands, including `dashboard`. `references/` contains routing and dispatch contracts; `docs/` explains behavior; `codex-skill/` contains the separate Codex flavor.

## Working conventions

- Follow the surrounding Python style: `snake_case` files and functions, `PascalCase` classes, `pathlib` for filesystem paths, and type hints on public interfaces.
- Keep prompt routing bounded and preserve deterministic fallbacks when optional model calls, caches, or the embedding daemon are unavailable. Preserve the difference between advisory and hard-tier enforcement.
- Keep user state out of the checkout. Do not commit real prompts, transcripts, credentials, or generated local caches. New tests should use synthetic prompts and temporary state, not the live `~/.claude` tree.
- `skills/skill-router/SKILL.md` is the editable Claude plugin skill. Regenerate the legacy root copy with `python3 scripts/sync_skill_md.py` and verify it with `--check`. Update matching references and check Codex parity when changing routing semantics.

## Checks

Run from the repo root. CI installs `pytest`, `pyyaml`, and `numpy`.

- Unit tests: `python3 -m pytest tests -q`; focused tests: `python3 -m pytest tests/test_<area>.py -q`.
- Routing calibration: `python3 tests/calibration.py --min-accuracy 95`.
- Public routing eval: `python3 scripts/eval/run_eval.py --out eval-out --min-top3 55 --max-false-ext 10 --compare docs/eval/v2.4.0-before/scorecard.json`.
- Local gate: `bash scripts/check.sh`; `--quick` skips calibration, and `--live` opts into installed-skill checks. The local gate includes `doctor.py --gate`; use the targeted test and eval commands for checkout-only validation.
- Dashboard: `python3 scripts/cli.py dashboard`. MCP: `python3 mcp/server.py` (stdio, not an HTTP service).
- For routing changes, include a prompt, expected behavior, and a regression test. Follow the PR checklist in `CONTRIBUTING.md`, including an Unreleased changelog entry for product changes. Recent commits mix descriptive summaries and area prefixes; no strict branch or commit naming convention was evident.

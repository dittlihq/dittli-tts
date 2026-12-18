# AGENTS.md

Guidance for AI coding assistants (Claude Code, Cursor, Aider, Copilot,
Codex, etc.) working in this repo. Human contributors: see
[README.md](./README.md) and [docs/](./docs/).

## What this project is

DittliTTS ships browser text-to-speech as three npm packages
(`packages/tts-core`, `packages/tts-en`, `packages/tts-de`, published as
`@dittli/tts-core`, `@dittli/tts-en`, `@dittli/tts-de`): a small
Apache-2.0 TTS model (credited in NOTICE) on our Rust/WebAssembly engine (`crates/dittli-engine`,
built into `packages/tts-core/engine/`). Two languages: English and German.

The Python side is dev tooling only (not published): the German G2P source
of truth, its tests, and the pack/engine build scripts. The TinyTTS-derived
VITS model, its training stack and the onnxruntime-web path were removed in
2.0.0 and live on in the git history.

## Layout

```
.
├── pyproject.toml, uv.lock          # Python dev tooling (uv)
├── package.json, package-lock.json  # Node config + canonical command runner
├── biome.json
│
├── crates/dittli-engine/            # Rust engine; `npm run engine:build` -> tts-core/engine/
├── packages/                        # npm workspace
│   ├── tts-core/                    # @dittli/tts-core — engine + runtime
│   ├── tts-en/                      # @dittli/tts-en  — English: model + JS G2P
│   └── tts-de/                      # @dittli/tts-de  — German: model + JS G2P
├── src/dittli_tts/text/             # german.py (source of truth) + normalization
├── scripts/                         # pack/engine builds, G2P codegen, publish check
├── examples/browser-vite/
├── tests/                           # See tests/README.md
└── docs/                            # Project history
```

## Naming

The upstream model's and its maker's names appear only in `NOTICE`, the
README's license section, and where a dev script must name the upstream
download or Python package. Not in identifiers, file names, package
metadata, comments or docs.

## Build / dev tooling

- **Python:** `uv` only — never use `pip install -r requirements.txt`,
  there is no `requirements.txt`. Use `uv sync` to install,
  `uv run <cmd>` to invoke. The lockfile is `uv.lock`.
- **Node:** `npm` (or `pnpm`/`yarn` if user prefers). Lockfile is
  `package-lock.json`.
- **Linting:** `npm run lint` (combines ruff + biome), `npm run lint:fix`.
  Specific subsets: `lint:py`, `lint:js`. Always run after a non-trivial
  change.

## Tests

`package.json` is the canonical command runner. See
[tests/README.md](./tests/README.md) for the full matrix.

Most useful invocations:

```bash
npm test                  # pytest (unit + G2P parity) and vitest
npm run test:js           # vitest only
npm run engine:test       # Rust engine
npm run test:publish      # pack, install and run the tarballs
```

Tests skip with clear messages when their dependency is missing — never
invent fixtures or commit large binaries to make a test pass.

## Authoritative invariants — DO NOT regress

1. **License attribution stays.** `LICENSE` keeps `Copyright 2025
   tronghieuit`; `NOTICE` and the README's "Original TinyTTS …" lines
   are required by the upstream Apache-2.0 fork. Renaming is fine
   anywhere else.
2. **Python ↔ JS G2P parity.** `src/dittli_tts/text/german.py`
   is the source of truth for the German npm pack;
   `packages/tts-de/src/g2p_de.js` mirrors it. Drift is the most common
   silent inference bug in this repo, so
   `tests/parity/test_g2p_de_parity.py` runs on every `npm test`. If you
   change either side, run `npm run g2p:gen` to regenerate
   `packages/tts-de/src/g2p_de_rules.json` and re-run the parity test.
3. **No new HuggingFace dependency.** Nothing shipped fetches from HF
   Hub or uses `huggingface_hub`; pack assets are served by the app.
   Dev-time downloads in `scripts/` are fine.
4. **No GPL code in shipped packages** (e.g. espeak-ng). The G2P is our
   own rules plus permissively licensed lexicons.
5. **NOTICE copies stay in sync.** Each package carries the root
   `LICENSE` and `NOTICE`; `scripts/check-publish-assets.js` fails
   publishing when they differ.

## Branches

Long-lived development branches:

- `develop` — primary integration branch
- `cleanup` — current refactor base
- `claude/cleanup-rename-reorganize-*` — agent work branches

Default to working on `claude/<short-task-name>-<random-suffix>`. Only
push to the branch the user names; never to `main`/`master`/`develop`
without explicit instruction.

## House style

- **Tone in code & PRs:** terse, factual, no marketing. The README's
  "ultra-lightweight" / "blazingly fast" is enough for users; internal
  comments and commit messages are technical.
- **Comments:** only when the *why* isn't obvious from a well-named
  identifier. Don't restate what the code does.
- **No emojis** in code, comments, commit messages, or docs unless the
  user explicitly asks.
- **Commit messages:** subject summarises the *why*, body lists the
  concrete changes. Use a single-line subject under ~72 chars; group
  related work into one commit rather than mechanical per-file commits.
- **Backwards-compat shims:** don't add them unless asked. If a
  refactor breaks a caller, change the caller too in the same commit.

## Things to ask the user before doing

- **Renaming a published artifact** (npm `@dittli/tts-*`) — version bump implications.
- **Force-push, history rewrite, branch deletion.** Always confirm.
- **Adding a new dependency** unless it directly replaces a heavier one.
- **Creating a PR.** Don't open one without explicit instruction.
- **Touching `LICENSE` / `NOTICE`** — you almost certainly shouldn't.

## Things you can do without asking

- Edit / refactor / write tests inside `src/`, `packages/`, `crates/`, `scripts/`,
  `tests/`.
- Run `pytest`, `npm test`, `npm run lint`, `uv sync`.
- Update docs in `docs/` and READMEs to match code reality.
- Delete obviously stale temporary files (debug scripts, sample wavs,
  scratch notebooks) — but check `git log -- <path>` first.

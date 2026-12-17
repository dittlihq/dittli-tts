# Tests

`package.json` is the canonical entry point:

| Command | What it runs |
|---|---|
| `npm test` | pytest (`tests/unit`, `tests/parity`) and vitest (`tests/js`) |
| `npm run test:unit` | `tests/unit/` — German G2P rules and normalization |
| `npm run test:parity` | `tests/parity/` — Python vs JS German G2P (needs Node) |
| `npm run test:js` | `tests/js/` — tts-core with a mocked engine, JS G2P, audio scheduling |
| `npm run engine:test` | Rust engine; set `KITTEN_WEIGHTS` / `KITTEN_REF_DIR` for the reference comparison |
| `npm run test:publish` | packs, installs and runs the tarballs in a scratch project |
| `npm run test:all` | pytest, vitest and the engine test |

## Layout

```
tests/
├── conftest.py   # repo_root, node_bin
├── unit/         # german_kitten rules, initialisms, numbers, abbreviations
├── parity/       # Python <-> JS German G2P drift detector
└── js/           # vitest suites + fixtures
```

The parity test skips with a message when `node` is not on PATH.

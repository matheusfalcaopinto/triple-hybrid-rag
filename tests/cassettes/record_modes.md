# VCR Record Modes

Use repository-local cassettes under `tests/cassettes`.

## Safe replay

```bash
uv run pytest --record-mode=none --block-network tests/test_vcr*.py tests/cassettes -v
```

## Record once

```bash
uv run pytest --record-mode=once tests/test_vcr*.py tests/cassettes -v
```

## Rewrite cassettes

```bash
uv run pytest --record-mode=rewrite tests/test_vcr*.py tests/cassettes -v
```

## Notes

- Keep API keys out of committed cassettes.
- Use `--block-network` for replay and fake-provider runs.
- Redaction rules scrub authorization headers, cookies, query secrets, and JSON secret fields.

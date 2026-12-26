# Contributing

Issues and pull requests are welcome. For anything larger than a small fix, open an issue first so we can agree on the approach.

## Setup

```bash
uv sync
uv run python scripts/fetch_data.py
```

## Checks

CI runs these, so run them before you open a pull request.

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
uv run python scripts/reproduce.py --fast
```

## What a change needs

- A test. A new formula cites its source and reproduces a worked number from it where one exists.
- Where the code departs from a paper, say so in [PAPER.md](PAPER.md).
- Do not commit downloaded market data.


Contributions are released under the licence in [LICENSE](LICENSE).

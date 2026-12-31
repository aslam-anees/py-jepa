"""Support python -m pyjepa with the same interface as the console script."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())

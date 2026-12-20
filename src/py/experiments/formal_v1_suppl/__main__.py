"""CLI entry point for the M10-CPU supplement experiment package."""
import sys

from .runner import main

if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))

"""Module entry point: ``python -m cognit ...`` dispatches to the CLI."""
import sys

from cognit.cli import main

if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Entry point for diff-cite."""

import sys

from diff_cite.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

"""Bootstrap the AutoForge ACP stdio server from a source checkout.

Puts the repository root on sys.path so `import autoforge` works whatever
working directory the ACP client starts the process in, then hands over to
`autoforge.acp.main()`. Equivalent to `python -m autoforge.acp` for clients
that take a single script path instead of an installed console script.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from autoforge.acp import main

if __name__ == "__main__":
    raise SystemExit(main())

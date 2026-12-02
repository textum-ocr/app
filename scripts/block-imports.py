#!/usr/bin/env python3
import sys
import runpy
import argparse
import os
from importlib.abc import MetaPathFinder

def _matches_blocked(fullname, blocked):
    for entry in blocked:
        if entry.endswith(".*"):
            prefix = entry[:-2]
            # match only submodules, not the top-level itself
            if fullname.startswith(prefix + ".") and fullname != prefix:
                return True
        else:
            if fullname == entry or fullname.startswith(entry + "."):
                return True
    return False


class BlockImports(MetaPathFinder):
    """Wrap an existing meta-path finder so blocked modules appear absent.

    Returning None from find_spec mirrors Nuitka --nofollow-import-to semantics:
    importlib.util.find_spec() returns None while import statements raise
    ModuleNotFoundError.
    """

    def __init__(self, blocked, wrapped=None):
        self.blocked = set(blocked)
        self._wrapped = wrapped

    def find_spec(self, fullname, path=None, target=None):
        if _matches_blocked(fullname, self.blocked):
            return None
        if self._wrapped is None:
            return None
        return self._wrapped.find_spec(fullname, path, target)

    def __getattr__(self, name):
        if self._wrapped is None:
            raise AttributeError(name)
        return getattr(self._wrapped, name)


def load_blocked(file_path):
    blocked = []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                # Strip whitespace and inline comments
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "#" in line:
                    line = line.split("#", 1)[0].strip()
                if line:
                    blocked.append(line)
    except FileNotFoundError:
        print(f"Warning: blocklist file {file_path!r} not found")
    return blocked

def main():
    parser = argparse.ArgumentParser(
        description="Run a Python script but block certain modules"
    )
    parser.add_argument(
        "--blocklist",
        "-b",
        help="Path to file with modules to block (one per line)",
        default="packaging/nuitka-exclusions.txt",
    )
    parser.add_argument("script", help="Target script to run")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments for the script")
    args = parser.parse_args()

    # Load blocked modules
    blocked = load_blocked(args.blocklist)
    if blocked:
        sys.meta_path[:] = [
            BlockImports(blocked, finder) if hasattr(finder, "find_spec") else finder
            for finder in sys.meta_path
        ]

    # Resolve script path and add its directory (project root) to sys.path
    script_path = os.path.abspath(args.script)
    project_root = os.path.dirname(script_path)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # Adjust sys.argv for the target script
    sys.argv = [args.script] + args.args

    # Run the target script in __main__ context
    runpy.run_path(script_path, run_name="__main__")

if __name__ == "__main__":
    main()

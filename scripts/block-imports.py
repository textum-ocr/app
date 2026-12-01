#!/usr/bin/env python3
import sys
import runpy
import argparse
import os
from importlib.abc import MetaPathFinder

class BlockImports(MetaPathFinder):
    def __init__(self, blocked):
        # Convert wildcard specs into tuples for easy matching
        self.blocked = set(blocked)

    def find_spec(self, fullname, path, target=None):
        for blocked in self.blocked:
            if blocked.endswith(".*"):
                prefix = blocked[:-2]
                # match only submodules, not the top-level itself
                if fullname.startswith(prefix + ".") and fullname != prefix:
                    raise ImportError(f"Module {fullname!r} is blocked (matches {blocked!r})")
            else:
                # exact match or prefix match (previous behavior)
                if fullname == blocked or fullname.startswith(blocked + "."):
                    raise ImportError(f"Module {fullname!r} is blocked (matches {blocked!r})")
        return None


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
        sys.meta_path.insert(0, BlockImports(blocked))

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

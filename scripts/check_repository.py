"""Check public repository structure and generated presentation without changing evidence."""

import ast
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def unique_pairs(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("Duplicate JSON key: " + k)
        result[k] = v
    return result


def bad_constant(value):
    raise ValueError("Invalid JSON constant: " + value)


def main():
    paths = (
        subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT
        )
        .decode()
        .split("\0")
    )
    counts = {"files": 0, "python": 0, "json": 0, "local_markdown_links": 0}
    for name in sorted(set(paths) - {""}):
        p = ROOT / name
        if not p.exists():
            raise ValueError("Tracked or candidate public file is missing: " + name)
        counts["files"] += 1
        if p.suffix == ".py":
            ast.parse(p.read_text(), filename=name)
            counts["python"] += 1
        elif p.suffix == ".json":
            json.loads(p.read_text(), object_pairs_hook=unique_pairs, parse_constant=bad_constant)
            counts["json"] += 1
        elif p.suffix == ".md":
            for m in re.finditer(r"(?<!!)\[[^\]]+\]\(([^)]+)\)", p.read_text()):
                target = m.group(1).split("#")[0]
                if not target or re.match(r"\w+://", target) or target.startswith("mailto:"):
                    continue
                if not (p.parent / target).exists():
                    raise ValueError("Broken local link: " + name + " -> " + target)
                if "#" in m.group(1):
                    fragment = m.group(1).split("#", 1)[1]
                    destination = p.parent / target if target else p
                    if fragment and destination.is_file() and destination.suffix == ".md":
                        headings = [
                            re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
                            for title in re.findall(
                                r"^#{1,6}\s+(.+)$", destination.read_text(), re.M
                            )
                        ]
                        if fragment not in headings:
                            raise ValueError("Broken heading link: " + name + " -> " + m.group(1))
                counts["local_markdown_links"] += 1
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    version = re.search(r"^version: (.+)$", (ROOT / "CITATION.cff").read_text(), re.M).group(1)
    code = re.search(
        r'__version__ = "([^"]+)"', (ROOT / "src/redteam_lab/__init__.py").read_text()
    ).group(1)
    if not metadata["version"] == version == code:
        raise ValueError("Inconsistent release versions")
    subprocess.run([sys.executable, "scripts/render_release.py", "--check"], cwd=ROOT, check=True)
    subprocess.run(["node", "--check", "docs/app.js"], cwd=ROOT, check=True)
    subprocess.run(["node", "tests/test_viewer.cjs"], cwd=ROOT, check=True)
    print(json.dumps({"status": "passed", **counts}))


if __name__ == "__main__":
    main()

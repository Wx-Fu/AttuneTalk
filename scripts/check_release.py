"""Check publishable files for personal paths and common credential formats.

Values are never printed. This is a release guard, not a full secret detector.
"""

import re
import subprocess
from pathlib import Path


PATTERNS = {
    "personal absolute path": re.compile(r"(?:/Users/|/home/|/root/)[A-Za-z0-9_.-]+/"),
    "private mount path": re.compile(r"(?:/mnt/|/workspace/|/data/)[A-Za-z0-9_.-]+/"),
    "API credential": re.compile(
        r"\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"
    ),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "literal credential": re.compile(
        r"""(?i)["']?(?:api_key|access_token|password|secret_key)["']?\s*[:=]\s*["'][A-Za-z0-9_+/=-]{12,}["']"""
    ),
}


def main():
    root = Path(__file__).resolve().parents[1]
    names = (
        subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root,
        )
        .decode()
        .split("\0")
    )
    findings = []
    checked = 0
    for name in sorted(set(names) - {""}):
        path = root / name
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        checked += 1
        for number, line in enumerate(text.splitlines(), 1):
            for label, pattern in PATTERNS.items():
                if pattern.search(line):
                    findings.append(f"{name}:{number}: {label}")
    for finding in findings:
        print(finding)
    print(f"Checked {checked} text files; {len(findings)} potential disclosures.")
    raise SystemExit(bool(findings))


if __name__ == "__main__":
    main()

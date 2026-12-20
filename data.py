"""Download only published benchmark files and verify bytes before parsing."""
from hashlib import sha256
from pathlib import Path
import subprocess

SOURCES = {'wine.zip': ('https://archive.ics.uci.edu/static/public/186/wine+quality.zip', '3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4')}


def prepare():
    for name, (url, digest) in SOURCES.items():
        path = Path(name)
        if not path.exists():
            subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", name], check=True)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected data in {name}. Check the upstream release.")


if __name__ == "__main__":
    prepare()

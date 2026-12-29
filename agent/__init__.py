import os
from pathlib import Path

# Read KEY=value lines from the project's .env file, if there is one.
_env = Path(__file__).resolve().parent.parent / ".env"
if _env.is_file():
    for _line in _env.read_text(encoding="utf-8-sig").splitlines():
        _name, _sep, _value = _line.strip().partition("=")
        if _sep and not _name.startswith("#"):
            os.environ.setdefault(_name.strip(), _value.strip().strip("\"'"))
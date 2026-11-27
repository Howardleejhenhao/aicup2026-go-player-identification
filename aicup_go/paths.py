"""Code and data locations.

* Code: this repository (``REPO``).  Nothing is ever written into it.
* Data: one root directory, the environment variable ``AICUP_GO_ROOT`` (default ``<repo>/workdir``).  Every input, cache, model and
  output lives below it, in the layout of ``configs/paths.json``.

Relative paths given on a command line are resolved against ``AICUP_GO_ROOT`` (see :func:`resolve`), so every program behaves the same
whatever the current directory is.
"""
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(REPO, "configs")


def data_root() -> str:
    """Absolute path of ``$AICUP_GO_ROOT`` (default ``<repo>/workdir``)."""
    return os.path.abspath(os.path.expanduser(os.environ.get("AICUP_GO_ROOT", os.path.join(REPO, "workdir"))))


def resolve(p: str) -> str:
    """Absolute path: ``p`` itself if absolute, else ``p`` below ``AICUP_GO_ROOT``."""
    return p if os.path.isabs(p) else os.path.join(data_root(), p)


def load_config(name: str):
    """Parsed JSON file ``configs/<name>`` (name with extension)."""
    with open(os.path.join(CONFIGS, name)) as f:
        return json.load(f)


_LAYOUT = None


def path(key: str, **fields) -> str:
    """Absolute path of a layout entry of ``configs/paths.json``; ``fields`` fill its ``{placeholders}``."""
    global _LAYOUT
    if _LAYOUT is None:
        _LAYOUT = load_config("paths.json")
    return resolve(_LAYOUT[key].format(**fields))


def ensure_parent(p: str) -> str:
    """Output file ``p``: create its parent directory and refuse to write through a symlink (data roots are often symlink farms over
    read-only inputs; writing through a link would overwrite the linked file).  Returns ``p``."""
    if os.path.islink(p):
        raise RuntimeError(f"refusing to overwrite a symlinked file: {p}")
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    return p

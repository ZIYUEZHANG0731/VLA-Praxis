"""Resolve tool paths once and pass the checked path to the native tool."""

from pathlib import Path


def check(name, requested, repo, out, memory):
    repo, out, memory = (Path(folder).resolve() for folder in (repo, out, memory))
    guides = repo / "robots/libero/guides"
    notes = out / "notes"
    try:
        path = (repo / str(requested)).resolve() if requested else out
    except (ValueError, OSError, RuntimeError):
        return False, ""
    if name in ("read_text_file", "list_dir"):
        allowed = any(path.is_relative_to(root) for root in (guides, memory, out))
    elif name == "write_text_file":
        allowed = (
            path.is_relative_to(notes)
            and path.suffix in (".md", ".txt")
            and not path.is_relative_to(memory)
            and not path.is_relative_to(guides)
        )
    else:
        allowed = False
    return allowed, str(path)

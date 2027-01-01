#!/usr/bin/env python3
"""No tracked source file is longer than LIMIT lines (as `wc -l` counts them).

    python3 tools/check_file_lines.py

A tracked file is source when its name is in SOURCE_NAMES or its extension is in SOURCE; tests count. Documents,
data and binary files (DATA, DATA_NAMES) have no limit. A tracked file in neither list fails the check until it is
classified here, so a new kind of file cannot pass unseen.

The one exemption is vendored third-party code: the paths in VENDORED, each of which THIRD_PARTY_LICENSES must name.
A directory there is exempt as a whole except Basalt's own files inside it (OWN). tools/file_lines.allow lists the
legacy files still over the limit, with their line counts; a count may only go down, as in tools/platform_boundary.allow.
"""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
LIMIT = 1000

SOURCE = frozenset({".c", ".h", ".cpp", ".hpp", ".cu", ".cuh", ".inc", ".in", ".py", ".js", ".cjs", ".css", ".html",
                    ".sh", ".cmake", ".yml", ".yaml", ".toml", ".jinja", ".manifest"})
SOURCE_NAMES = frozenset({"CMakeLists.txt", "Dockerfile", "pytest.ini"})
DATA = frozenset({".json", ".md", ".txt", ".ids", ".prof", ".tsv", ".allow", ".lock",  # documents, fixtures, lists
                  ".svg", ".png", ".ico", ".webp", ".gif", ".woff2", ".mp4", ".webm"})  # images, fonts, video
DATA_NAMES = frozenset({"LICENSE", "THIRD_PARTY_LICENSES", ".gitignore", ".gitattributes", ".dockerignore"})

# Third-party code kept as its upstream wrote it. A path ending in "/" is a directory.
VENDORED = (
    "include/basalt/ggml/",
    "src/kernels/cpu/ggml/",
    "src/prefill/mmq/",
    "src/vision/stb_image.h",
    "serve/models/deepseek41_encoding.py",
    "serve/models/qwen4_encoding.py",
    "serve/web/marked.js",
    "tools/ggufq.py",
)
# Basalt's own files inside the vendored directories: the limit applies to them.
OWN = frozenset({
    "src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp",
    "src/kernels/cpu/ggml/ggml_mxfp4_neon.inc",
    "src/kernels/cpu/ggml/ggml_mxfp8_neon.inc",
    "src/kernels/cpu/ggml/ggml_nvfp4_neon.inc",
    "src/prefill/mmq/mmq_host.cu",
})


def kind(path: str) -> str | None:
    """"source", "data", or None for a file neither list names."""
    name = path.rsplit("/", 1)[-1]
    if name in SOURCE_NAMES:
        return "source"
    if name in DATA_NAMES:
        return "data"
    ext = pathlib.PurePosixPath(name).suffix
    if ext in SOURCE:
        return "source"
    if ext in DATA:
        return "data"
    return None


def under(path: str, entry: str) -> bool:
    return path.startswith(entry) if entry.endswith("/") else path == entry


def vendored(path: str) -> bool:
    return path not in OWN and any(under(path, v) for v in VENDORED)


def legacy(root: pathlib.Path) -> dict[str, int]:
    """tools/file_lines.allow: the legacy files over the limit and their allowed counts."""
    allow = {}
    path = root / "tools" / "file_lines.allow"
    if not path.is_file():
        return allow
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        count, path = line.split(None, 1)
        allow[path] = int(count)
    return allow


def line_count(path: pathlib.Path) -> int:
    return path.read_bytes().count(b"\n")


def problems(root: pathlib.Path, files: list[str], licenses: str) -> list[str]:
    """What fails the check for the tracked `files` of the tree at `root`, one line each."""
    out = []
    allow = legacy(root)
    for v in VENDORED:
        if v not in licenses:
            out.append(f"{v}: listed as vendored but THIRD_PARTY_LICENSES does not name it")
        if not any(under(f, v) for f in files):
            out.append(f"{v}: listed as vendored but no tracked file is there")
    for own in sorted(OWN):
        if own not in files:
            out.append(f"{own}: listed as Basalt's own file in a vendored directory but it is not tracked")
    long = []
    seen = set()
    for f in files:
        k = kind(f)
        if k is None:
            out.append(f"{f}: unclassified file type: add it to SOURCE or DATA in tools/check_file_lines.py")
        elif k == "source" and not vendored(f) and (root / f).is_file():
            n = line_count(root / f)
            seen.add(f)
            limit = allow.get(f, LIMIT)
            if n > limit:
                long.append((n, f, limit))
            elif f in allow and n <= LIMIT:
                out.append(f"{f}: is down to {n} lines (allowlist says {allow[f]}); lower or remove it in tools/file_lines.allow")
    for path, count in sorted(allow.items()):
        if path not in seen:
            out.append(f"{path}: listed in tools/file_lines.allow but it is not a tracked source file over the limit")
    out += [f"{f}: {n} lines (the limit is {limit})" for n, f, limit in sorted(long, key=lambda x: (-x[0], x[1]))]
    return out


def tracked(root: pathlib.Path) -> list[str]:
    r = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True)
    return [f for f in r.stdout.decode("utf-8", "surrogateescape").split("\0") if f]


def main() -> int:
    found = problems(ROOT, tracked(ROOT), (ROOT / "THIRD_PARTY_LICENSES").read_text(encoding="utf-8"))
    if found:
        print(f"file lines: {len(found)} problems:", file=sys.stderr)
        for line in found:
            print("  " + line, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

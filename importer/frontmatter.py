"""Minimal YAML front-matter parser.

Obsidian notes use the `---\\nYAML\\n---\\nbody` convention. We parse this with
PyYAML rather than adding the `python-frontmatter` dependency — the splitting
logic is a handful of lines, so per the dependency policy we don't pull in a
package for it. PyYAML is already a project dependency.
"""

from __future__ import annotations

from typing import Any

import yaml

_DELIM = "---"


def parse_frontmatter(text: str | None) -> tuple[dict[str, Any], str]:
    """Split a markdown document into (metadata, body).

    Returns an empty dict for metadata when there is no front-matter, when the
    front-matter block is malformed, or when it isn't a mapping. The body is
    always returned (the whole text when there is no front-matter).

    Edge cases handled explicitly:
    - No leading delimiter -> ({}, text)
    - Leading delimiter but no closing delimiter -> ({}, text) (malformed)
    - Empty front-matter block -> ({}, body)
    - Front-matter that parses to a non-dict (e.g. a bare list) -> ({}, body)
    - A leading UTF-8 BOM before the delimiter.
    """
    if text is None:  # defensive: callers may hand us None from odd reads
        return {}, ""

    stripped = text.lstrip("﻿")  # tolerate a BOM
    if not stripped.startswith(_DELIM):
        return {}, text

    # Find the closing delimiter on its own line after the opening one.
    lines = stripped.split("\n")
    # lines[0] is the opening "---" (possibly with trailing whitespace).
    closing_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == _DELIM:
            closing_idx = i
            break
    if closing_idx is None:
        return {}, text  # malformed: no closing delimiter

    fm_block = "\n".join(lines[1:closing_idx])
    body = "\n".join(lines[closing_idx + 1 :])
    # A common Obsidian quirk: a single leading newline before the body.
    body = body[1:] if body.startswith("\n") else body

    if not fm_block.strip():
        return {}, body

    try:
        meta = yaml.safe_load(fm_block)
    except yaml.YAMLError:
        return {}, body

    if not isinstance(meta, dict):
        return {}, body
    return meta, body

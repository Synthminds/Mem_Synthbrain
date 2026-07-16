from importer.frontmatter import parse_frontmatter


def test_no_frontmatter_returns_whole_body():
    text = "# Title\n\nJust a note."
    meta, body = parse_frontmatter(text)
    assert meta == {}
    assert body == text


def test_basic_frontmatter():
    text = "---\ntitle: Hello\ntags:\n  - a\n  - b\n---\nBody here"
    meta, body = parse_frontmatter(text)
    assert meta["title"] == "Hello"
    assert meta["tags"] == ["a", "b"]
    assert body == "Body here"


def test_empty_frontmatter_block():
    text = "---\n---\nBody"
    meta, body = parse_frontmatter(text)
    assert meta == {}
    assert body == "Body"


def test_unclosed_frontmatter_is_treated_as_plain_text():
    text = "---\ntitle: oops\nno closing delimiter"
    meta, body = parse_frontmatter(text)
    assert meta == {}
    assert body == text


def test_malformed_yaml_returns_empty_meta():
    text = "---\n: : : not valid\n\t- broken\n---\nBody"
    meta, body = parse_frontmatter(text)
    assert meta == {}
    assert body == "Body"


def test_non_mapping_frontmatter_returns_empty_meta():
    text = "---\n- just\n- a\n- list\n---\nBody"
    meta, body = parse_frontmatter(text)
    assert meta == {}
    assert body == "Body"


def test_bom_tolerated():
    text = "﻿---\ntitle: BOMy\n---\nBody"
    meta, body = parse_frontmatter(text)
    assert meta["title"] == "BOMy"


def test_none_input():
    assert parse_frontmatter(None) == ({}, "")

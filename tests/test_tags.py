from importer.tags import build_tags, slugify


def test_slugify_handles_emoji_and_spaces():
    assert slugify("🤖 Prompts") == "prompts"
    assert slugify("Math & Comp Sci") == "math-comp-sci"
    assert slugify("Acme Labs") == "acme-labs"


def test_project_target_tag_set():
    tags = build_tags("migrate", "Projects/Acme Labs")
    assert "status/active" in tags
    assert "type/project" in tags
    assert "project/acme-labs" in tags
    assert "domain/acme-labs" in tags
    assert "priority/medium" in tags


def test_reference_target_is_type_reference_with_no_project_tag():
    tags = build_tags("migrate", "Reference/Prompts")
    assert "type/reference" in tags
    assert not any(t.startswith("project/") for t in tags)
    assert "domain/prompts" in tags


def test_archive_only_sets_archived_status():
    tags = build_tags("archive-only", None)
    assert "status/archived" in tags
    assert "type/idea" in tags  # no target -> idea


def test_frontmatter_tags_merged_without_clobbering_namespaces():
    meta = {"tags": ["#status/complete", "ai", "research"]}
    tags = build_tags("migrate", "Reference/AI", meta)
    # Canonical status set by disposition wins; duplicate namespace not added.
    assert "status/active" in tags
    assert "status/complete" not in tags
    # New, non-namespaced tags are carried through.
    assert "ai" in tags
    assert "research" in tags


def test_tags_are_deduplicated_and_ordered():
    meta = {"tags": ["priority/medium", "priority/medium"]}
    tags = build_tags("migrate", "Reference/AI", meta)
    assert tags.count("priority/medium") == 1
    assert tags[0] == "status/active"  # status leads


def test_frontmatter_tags_as_string():
    meta = {"tags": "ml, llm prompts"}
    tags = build_tags("migrate", "Reference/AI", meta)
    assert "ml" in tags
    assert "llm" in tags
    assert "prompts" in tags

from importer.cli import main


def test_cli_dry_run_pilot_real_manifest(capsys):
    # Uses the committed phase1-triage.json and the real Prompts pilot folder.
    rc = main(["--pilot"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert "Nothing was written" in out


def test_cli_commit_without_mem_key_exits_3(capsys, monkeypatch):
    monkeypatch.delenv("MEM_API_KEY", raising=False)
    rc = main(["--pilot", "--commit"])
    # LiveMemClient needs MEM_API_KEY -> RuntimeError handled, exit 3.
    assert rc == 3


def test_cli_bad_subtree_returns_error(capsys):
    rc = main(["--subtree", "does/not/exist"])
    assert rc == 2


def test_cli_limit_caps_planned(capsys):
    rc = main(["--limit", "1", "--pilot", "-v"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Planned notes: 1" in out

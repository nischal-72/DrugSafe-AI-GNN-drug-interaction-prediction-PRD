"""scripts/train_final.py provenance: full HEAD hash and working-tree dirty flag."""

import subprocess

from scripts.train_final import git_provenance


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_git_provenance_records_head_and_dirty_flag(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("a")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "init")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True).strip()

    clean = git_provenance(tmp_path)
    assert clean == {"git_commit": head, "working_tree_dirty": False}
    assert len(clean["git_commit"]) == 40

    (tmp_path / "a.txt").write_text("changed")
    assert git_provenance(tmp_path)["working_tree_dirty"] is True


def test_git_provenance_outside_repo(tmp_path):
    assert git_provenance(tmp_path / "missing") == {"git_commit": "unknown", "working_tree_dirty": None}

from src.models.utils import data_version, git_commit


def test_data_version_unversioned(tmp_path):
    assert data_version(tmp_path) == "unversioned"


def test_data_version_reads_md5(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/raw.dvc").write_text("outs:\n- md5: abc123.dir\n  size: 1\n  path: raw\n")
    assert data_version(tmp_path) == "abc123.dir"


def test_git_commit_outside_repo(tmp_path):
    assert git_commit(tmp_path) in ("unknown",) or len(git_commit(tmp_path)) == 40

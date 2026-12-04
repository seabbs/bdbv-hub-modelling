"""The Zenodo client against a stand-in deposit API (`zenodo_fake`).

`flowlib.zenodo.deposit` makes a record, or a new version of the record
named, uploads the files, sets the metadata and publishes only when
asked. A dry run writes nothing, and a record already holding the
version, or a missing token, is refused.
"""

import tarfile

import pytest
from flowlib import zenodo
from zenodo_fake import TOKEN, FakeZenodo

META = {"title": "Simulations", "upload_type": "dataset"}


@pytest.fixture
def fake():
    server = FakeZenodo()
    yield server
    server.close()


def _client(fake, token=TOKEN):
    return zenodo.Client(fake.url, token)


def _files(tmp_path):
    a = tmp_path / "a.tar"
    a.write_bytes(b"a" * 1000)
    readme = tmp_path / "README.md"
    readme.write_text("# Simulations\n")
    return [a, readme]


def _writes(fake):
    return [c for c in fake.calls if c[0] != "GET"]


def test_a_first_deposit_makes_a_draft_and_leaves_it(fake, tmp_path):
    got = zenodo.deposit(
        _client(fake),
        record=None,
        version="grid-abc",
        files=_files(tmp_path),
        metadata=META,
        publish=False,
    )
    assert got["action"] == "create"
    assert not got["published"]
    (dep,) = fake.depositions.values()
    assert not dep["submitted"]
    assert dep["metadata"]["version"] == "grid-abc"
    assert dep["metadata"]["title"] == "Simulations"
    assert sorted(f["filename"] for f in dep["files"]) == ["README.md", "a.tar"]
    assert fake.records == {}


def test_publishing_returns_the_record_and_concept_doi(fake, tmp_path):
    got = zenodo.deposit(
        _client(fake),
        record=None,
        version="grid-abc",
        files=_files(tmp_path),
        metadata=META,
        publish=True,
    )
    assert got["published"]
    rec = fake.records[got["record"]]
    assert got["doi"] == rec["doi"]
    assert got["concept_doi"] == rec["conceptdoi"]


def test_a_changed_version_is_a_new_version_of_the_record(fake, tmp_path):
    old = fake.publish_record("grid-old")
    fake.depositions[old]["files"] = [
        {"id": "f0-stale.tar", "filename": "stale.tar", "data": ""}
    ]
    got = zenodo.deposit(
        _client(fake),
        record=old,
        version="grid-new",
        files=_files(tmp_path),
        metadata=META,
        publish=True,
    )
    assert got["action"] == "newversion"
    rec = fake.records[got["record"]]
    assert got["record"] != old
    # One concept: the new version sits beside the old one.
    assert rec["conceptrecid"] == fake.records[old]["conceptrecid"]
    # The old version's files are not carried over.
    assert sorted(f["key"] for f in rec["files"]) == ["README.md", "a.tar"]
    assert rec["metadata"]["version"] == "grid-new"


def test_a_record_holding_the_version_is_refused(fake, tmp_path):
    old = fake.publish_record("grid-abc")
    with pytest.raises(zenodo.RefusedError, match="grid-abc"):
        zenodo.deposit(
            _client(fake),
            record=old,
            version="grid-abc",
            files=_files(tmp_path),
            metadata=META,
            publish=True,
        )
    assert _writes(fake) == []


def test_without_a_token_nothing_is_sent(fake, tmp_path):
    with pytest.raises(zenodo.RefusedError, match="ZENODO_TOKEN"):
        zenodo.deposit(
            _client(fake, token=""),
            record=None,
            version="grid-abc",
            files=_files(tmp_path),
            metadata=META,
            publish=False,
        )
    assert fake.calls == []


def test_a_dry_run_writes_nothing(fake, tmp_path):
    old = fake.publish_record("grid-old")
    got = zenodo.deposit(
        _client(fake, token=""),
        record=old,
        version="grid-new",
        files=_files(tmp_path),
        metadata=META,
        publish=True,
        dry_run=True,
    )
    assert got["action"] == "newversion"
    assert got["dry_run"]
    assert _writes(fake) == []
    assert got["files"] == {"a.tar": 1000, "README.md": 14}


def test_a_missing_record_is_refused(fake, tmp_path):
    with pytest.raises(zenodo.RefusedError, match="999"):
        zenodo.deposit(
            _client(fake),
            record=999,
            version="grid-abc",
            files=_files(tmp_path),
            metadata=META,
            publish=False,
        )


def test_an_http_error_names_the_call(fake):
    with pytest.raises(zenodo.ZenodoError, match="404"):
        _client(fake).deposition(12345)


def test_the_sandbox_is_its_own_host():
    assert zenodo.base_url(sandbox=False) == "https://zenodo.org"
    assert zenodo.base_url(sandbox=True) == "https://sandbox.zenodo.org"


def test_the_base_can_be_set_for_tests(monkeypatch):
    monkeypatch.setenv(zenodo.URL_ENV, "http://127.0.0.1:1")
    assert zenodo.base_url(sandbox=True) == "http://127.0.0.1:1"


def test_an_archive_is_the_same_bytes_each_time(tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "b.csv").write_text("b\n")
    (tmp_path / "in" / "a.csv").write_text("a\n")
    members = {
        "r1/b.csv": tmp_path / "in" / "b.csv",
        "r1/a.csv": tmp_path / "in" / "a.csv",
    }
    one = zenodo.archive(tmp_path / "one.tar", members)
    (tmp_path / "in" / "a.csv").touch()
    two = zenodo.archive(tmp_path / "two.tar", members)
    assert one.read_bytes() == two.read_bytes()
    with tarfile.open(one) as tar:
        assert tar.getnames() == ["r1/a.csv", "r1/b.csv"]


def test_the_sums_file_lists_each_file(tmp_path):
    files = _files(tmp_path)
    sums = zenodo.write_sums(tmp_path / "sha256sums.txt", files)
    lines = sums.read_text().splitlines()
    assert [line.split("  ")[1] for line in lines] == ["a.tar", "README.md"]
    assert lines[0].split("  ")[0] == zenodo.sha256(files[0])

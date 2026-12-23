"""Zenodo records of the simulations, checkpoints and paper outputs.

A plain-HTTPS client of Zenodo's deposit API (`Client`, the standard
library only) and `deposit`, which makes a record, or a new version of
the record named when its version differs, uploads its files, sets its
metadata and publishes it only when asked: otherwise it leaves a draft
to check on Zenodo. A record already holding the version is refused, as
is a write without a token. A dry run reads the record named, if any,
and writes nothing. `task workflow:publish-zenodo`
(workflow/scripts/publish_zenodo.py) gathers each record's files.

`archive` writes a tar whose bytes depend on its members' names and
contents only, so a record's checksums can be made again. `settings`
reads the records' creators, links and ids (workflow/zenodo.yaml) and
`metadata` makes a record's deposit metadata from them, under the
record's own licence (`licence`).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

ZENODO = "https://zenodo.org"
SANDBOX = "https://sandbox.zenodo.org"

URL_ENV = "BDBV_ZENODO_URL"
"""Zenodo's base URL, if not Zenodo's own (a test's stand-in)."""

TOKEN_ENV = "ZENODO_TOKEN"
"""The setting holding a Zenodo token with deposit rights."""

SUMS_FILE = "sha256sums.txt"
"""Each record's file with the SHA-256 of its other files."""

Opener = Callable[..., Any]


class ZenodoError(RuntimeError):
    """Zenodo answered a call with an error."""


class RefusedError(RuntimeError):
    """A deposit was refused before anything was written."""


def base_url(sandbox: bool) -> str:
    """Return Zenodo's base URL: `URL_ENV`, else the sandbox or Zenodo."""
    return os.environ.get(URL_ENV) or (SANDBOX if sandbox else ZENODO)


class Client:
    """Zenodo's deposit API at `base`, with `token` for writes."""

    def __init__(
        self,
        base: str,
        token: str,
        opener: Opener = urllib.request.urlopen,
    ) -> None:
        self.base = base.rstrip("/")
        self.token = token
        self.opener = opener

    def _call(
        self,
        method: str,
        url: str,
        body: Any = None,
        *,
        data: Any = None,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        """Send one request; return its JSON answer, None when empty."""
        if not url.startswith("http"):
            url = f"{self.base}{url}"
        heads = {"User-Agent": "bdbv-hub-modelling", **(headers or {})}
        if self.token:
            heads["Authorization"] = f"Bearer {self.token}"
        if body is not None:
            data = json.dumps(body).encode()
            heads["Content-Type"] = "application/json"
        request = urllib.request.Request(
            url, data=data, headers=heads, method=method
        )
        try:
            with self.opener(request, timeout=600) as resp:
                text = resp.read()
        except urllib.error.HTTPError as err:
            detail = err.read().decode(errors="replace")[:500]
            raise ZenodoError(f"{method} {url}: {err.code} {detail}") from err
        return json.loads(text) if text else None

    def record(self, record_id: int | str) -> dict[str, Any]:
        """Return a published record."""
        return self._call("GET", f"/api/records/{record_id}")

    def deposition(self, dep_id: int | str) -> dict[str, Any]:
        """Return a deposition, draft or published."""
        return self._call("GET", f"/api/deposit/depositions/{dep_id}")

    def create(self) -> dict[str, Any]:
        """Make an empty draft deposition; return it."""
        return self._call("POST", "/api/deposit/depositions", {})

    def new_version(self, record_id: int | str) -> dict[str, Any]:
        """Make a draft new version of a published record; return it."""
        done = self._call(
            "POST", f"/api/deposit/depositions/{record_id}/actions/newversion"
        )
        return self._call("GET", done["links"]["latest_draft"])

    def files(self, dep_id: int | str) -> list[dict[str, Any]]:
        """Return a deposition's files."""
        return self._call("GET", f"/api/deposit/depositions/{dep_id}/files")

    def delete_file(self, dep_id: int | str, file_id: str) -> None:
        """Remove a file from a draft deposition."""
        self._call(
            "DELETE", f"/api/deposit/depositions/{dep_id}/files/{file_id}"
        )

    def upload(self, bucket: str, path: Path) -> None:
        """Upload `path` to a deposition's bucket under its name."""
        with path.open("rb") as f:
            self._call(
                "PUT",
                f"{bucket}/{path.name}",
                data=f,
                headers={
                    "Content-Type": "application/octet-stream",
                    "Content-Length": str(path.stat().st_size),
                },
            )

    def set_metadata(
        self, dep_id: int | str, metadata: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Replace a draft's metadata."""
        return self._call(
            "PUT",
            f"/api/deposit/depositions/{dep_id}",
            {"metadata": dict(metadata)},
        )

    def publish(self, dep_id: int | str) -> dict[str, Any]:
        """Publish a draft; return the record."""
        return self._call(
            "POST", f"/api/deposit/depositions/{dep_id}/actions/publish"
        )


def deposit(
    client: Client,
    *,
    record: int | str | None,
    version: str,
    files: Sequence[Path],
    metadata: Mapping[str, Any],
    publish: bool,
    dry_run: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Deposit `files` as `version`: a new record, or a new version.

    With `record` (a published version's id), a new version of it, its
    files replaced; else a new record. Published only with `publish`,
    else left a draft.

    Returns
    -------
    dict
        `action` (`create` or `newversion`), `files` (name to bytes),
        `dry_run` and `published`; once written, the draft's `draft` id
        and `html` link, and once published the `record`, `doi` and
        `concept_doi`.

    Raises
    ------
    RefusedError
        If `record` is missing or already holds `version`, or a write
        has no token. Nothing is written.
    ZenodoError
        If Zenodo refuses a call.
    """
    if not dry_run and not client.token:
        raise RefusedError(
            f"set {TOKEN_ENV} (config/local.env) to a Zenodo token with "
            "deposit rights; nothing was sent"
        )
    action = "create"
    if record is not None:
        try:
            held = client.record(record)
        except ZenodoError as err:
            raise RefusedError(f"record {record} not found: {err}") from err
        if held.get("metadata", {}).get("version") == version:
            raise RefusedError(
                f"record {record} already holds version {version}: nothing "
                "has changed, so nothing is deposited"
            )
        action = "newversion"
    out: dict[str, Any] = {
        "action": action,
        "version": version,
        "files": {p.name: p.stat().st_size for p in files},
        "dry_run": dry_run,
        "published": False,
    }
    what = f"new version of record {record}" if record else "new record"
    log(f"{'dry run: ' if dry_run else ''}{what}, version {version}")
    for name, size in out["files"].items():
        log(f"  {name} ({size:,} bytes)")
    if dry_run:
        return out
    if action == "create":
        dep = client.create()
    else:
        dep = client.new_version(record)  # type: ignore[arg-type]
        for f in client.files(dep["id"]):
            client.delete_file(dep["id"], f["id"])
    for path in files:
        client.upload(dep["links"]["bucket"], path)
    client.set_metadata(dep["id"], {**metadata, "version": version})
    out |= {"draft": dep["id"], "html": dep["links"].get("html", "")}
    if not publish:
        log(f"draft {dep['id']} left unpublished: {out['html']}")
        return out
    done = client.publish(dep["id"])
    out |= {
        "published": True,
        "record": done.get("record_id", done.get("id")),
        "doi": done.get("doi", ""),
        "concept_doi": done.get("conceptdoi", ""),
    }
    log(
        f"published record {out['record']}: DOI {out['doi']}, concept "
        f"DOI {out['concept_doi']}"
    )
    return out


SETTINGS = Path(__file__).parents[1] / "zenodo.yaml"
"""The records' creators, licences, links and ids (workflow/zenodo.yaml)."""

RECORDS = ("sims", "checkpoints", "outputs")
"""The records, by the name `task workflow:publish-zenodo WHAT=` takes."""


def settings(path: Path = SETTINGS) -> dict[str, Any]:
    """Return the records' settings."""
    import yaml

    return yaml.safe_load(path.read_text())


def concept_doi(what: str, path: Path = SETTINGS) -> str:
    """Return record `what`'s concept DOI, empty until it is published."""
    return str((settings(path)["records"][what] or {}).get("doi") or "")


def licence(what: str, path: Path = SETTINGS) -> str:
    """Return record `what`'s licence, by its Zenodo id."""
    return str(settings(path)["records"][what]["licence"])


LICENCE_NAMES = {"cc-by-4.0": "CC-BY-4.0", "apache-2.0": "Apache-2.0"}
"""Each licence's SPDX name, by its Zenodo id."""


def metadata(
    config: Mapping[str, Any],
    what: str,
    title: str,
    description: str,
) -> dict[str, Any]:
    """Return record `what`'s deposit metadata, less its version.

    Its creators, own licence and keywords from `config` (`settings`), and
    links to the repository, the code's DOI and the other records' DOIs.
    """
    related = [
        {
            "identifier": config["repository"],
            "relation": "isSupplementTo",
            "resource_type": "software",
        }
    ]
    if config.get("code_doi"):
        related.append(
            {
                "identifier": config["code_doi"],
                "relation": "isSupplementTo",
                "resource_type": "software",
            }
        )
    for other in RECORDS:
        doi = (config["records"].get(other) or {}).get("doi")
        if other != what and doi:
            related.append(
                {
                    "identifier": doi,
                    "relation": "isRelatedTo",
                    "resource_type": "dataset",
                }
            )
    creators = [{k: v for k, v in c.items() if v} for c in config["creators"]]
    return {
        "upload_type": "dataset",
        "title": title,
        "description": description,
        "creators": creators,
        "license": config["records"][what]["licence"],
        "access_right": "open",
        "keywords": list(config.get("keywords") or []),
        "related_identifiers": related,
    }


def sha256(path: Path) -> str:
    """Return a file's SHA-256."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sums(out: Path, files: Iterable[Path]) -> Path:
    """Write the SHA-256 of each of `files` by name to `out`; return it."""
    out.write_text("".join(f"{sha256(p)}  {p.name}\n" for p in files))
    return out


def archive(out: Path, members: Mapping[str, Path]) -> Path:
    """Write an uncompressed tar of `members` (name to file) to `out`.

    In name order, each with no time, owner or mode of its own, so the
    same files give the same bytes. Written beside `out`, then moved in.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tar:
        for name in sorted(members):
            path = members[name]
            info = tarfile.TarInfo(name)
            info.size = path.stat().st_size
            info.mode = 0o644
            info.mtime = 0
            with path.open("rb") as f:
                tar.addfile(info, f)
    shutil.move(tmp, out)
    return out

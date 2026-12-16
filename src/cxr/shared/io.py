"""Reading and writing contract tables (Parquet) with schema, split-hash and test-lock checks.

Rules enforced here (implementation plan, Sections 4 and 5):
* every table is validated against its contract on write and on read;
* a split-dependent table carries the split hash in its Parquet metadata, and a
  read refuses a file whose hash differs from the current split;
* rows of the ``test`` split cannot be read before gate G-P4 unless the
  environment variable ``CXR_UNLOCK_TEST`` is set; every unlock is logged.
"""

from __future__ import annotations

import datetime as dt
import getpass
import hashlib
import io as _io
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cxr.shared.contracts import SchemaError, get_contract, validate

META_CONTRACT = b"cxr.contract"
META_VERSION = b"cxr.version"
META_SPLIT = b"cxr.split_hash"
UNLOCK_ENV = "CXR_UNLOCK_TEST"
UNLOCK_LOG = Path(os.environ.get("CXR_UNLOCK_LOG", "runs/test_unlock_log.txt"))


class TestLockError(PermissionError):
    """Raised when code tries to read the test split while the lock is on."""

    __test__ = False


def split_hash(split_df: pd.DataFrame) -> str:
    """SHA-256 of the split table in a canonical form (sorted by subject_id; columns
    subject_id, split, held_out_benchmark). Row order and extra columns do not matter."""
    validate(split_df, get_contract("split"))
    canon = split_df[["subject_id", "split", "held_out_benchmark"]].sort_values("subject_id")
    buf = _io.StringIO()
    canon.to_csv(buf, index=False, lineterminator="\n")
    return hashlib.sha256(buf.getvalue().encode()).hexdigest()


def is_test_unlocked() -> bool:
    return os.environ.get(UNLOCK_ENV, "") not in ("", "0", "false", "False")


def _log_unlock(what: str) -> None:
    UNLOCK_LOG.parent.mkdir(parents=True, exist_ok=True)
    with UNLOCK_LOG.open("a") as f:
        f.write(f"{dt.datetime.now(dt.UTC).isoformat()}\t{getpass.getuser()}\t{what}\n")


def guard_test(what: str) -> None:
    """Call before any code path that touches test patients. Raises unless unlocked; logs if unlocked."""
    if not is_test_unlocked():
        raise TestLockError(
            f"refusing to read test data ({what}): test split is locked until gate G-P4. "
            f"Set {UNLOCK_ENV}=1 only after the pre-registration is frozen."
        )
    _log_unlock(what)


def subjects_in(split_df: pd.DataFrame, split: str) -> set[str]:
    """Subject ids of one split. Reading ``test`` goes through the test lock."""
    if split == "test":
        guard_test("subjects_in(test)")
    return set(split_df.loc[split_df["split"] == split, "subject_id"])


def write_table(name: str, df: pd.DataFrame, path: str | Path, split_hash: str | None = None) -> Path:
    """Validate ``df`` against contract ``name`` and write Parquet with contract metadata.

    ``split_hash`` is required for split-dependent tables and stored in the file metadata.
    """
    c = get_contract(name)
    validate(df, c)
    if c.split_dependent and not split_hash:
        raise SchemaError(f"{c.cid} {name} depends on the split: pass split_hash")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta[META_CONTRACT] = c.cid.encode()
    meta[META_VERSION] = c.version.encode()
    if split_hash:
        meta[META_SPLIT] = split_hash.encode()
    pq.write_table(table.replace_schema_metadata(meta), path)
    return path


def read_metadata(path: str | Path) -> dict[str, str]:
    meta = pq.read_schema(path).metadata or {}
    return {k.decode(): v.decode() for k, v in meta.items() if k.startswith(b"cxr.")}


def read_table(name: str, path: str | Path, current_split_hash: str | None = None,
               split_df: pd.DataFrame | None = None, allow_test: bool = False) -> pd.DataFrame:
    """Read a contract table and validate it.

    * ``current_split_hash``: required for split-dependent tables; must equal the hash in the file.
    * ``split_df`` + ``allow_test=False`` (default): rows of test patients are dropped. With
      ``allow_test=True`` the test lock applies: it raises unless ``CXR_UNLOCK_TEST`` is set.
    """
    c = get_contract(name)
    meta = read_metadata(path)
    if meta.get("cxr.contract") not in (None, c.cid):
        raise SchemaError(f"{path} was written as {meta['cxr.contract']}, not {c.cid} {name}")
    if c.split_dependent:
        if not current_split_hash:
            raise SchemaError(f"{c.cid} {name} depends on the split: pass current_split_hash")
        if meta.get("cxr.split_hash") != current_split_hash:
            raise SchemaError(
                f"{path}: split hash {meta.get('cxr.split_hash')!r} does not match current split "
                f"{current_split_hash!r}; regenerate the table from the current split"
            )
    df = pd.read_parquet(path)
    validate(df, c)
    if split_df is not None and "subject_id" in df.columns:
        if allow_test:
            guard_test(f"read_table({name}, {path})")
        else:
            test_ids = set(split_df.loc[split_df["split"] == "test", "subject_id"])
            df = df[~df["subject_id"].isin(test_ids)].reset_index(drop=True)
    return df

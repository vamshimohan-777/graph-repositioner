"""Small helpers for DuckDB and Parquet."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq


def connect() -> duckdb.DuckDBPyConnection:
    return duckdb.connect()


def posix(path: Path | str) -> str:
    return Path(path).as_posix()


def glob_parquet(directory: Path) -> str:
    """A read_parquet argument covering every Parquet file directly under a directory."""
    return f"read_parquet('{posix(directory)}/*.parquet')"


def read_parquet(path: Path) -> str:
    return f"read_parquet('{posix(path)}')"


def sql_list(values: Iterable[str]) -> str:
    quoted = ["'" + str(v).replace("'", "''") + "'" for v in values]
    return "(" + ",".join(quoted) + ")" if quoted else "(NULL)"


def write_rows(path: Path, rows: Sequence[dict], schema: pa.Schema) -> None:
    """Write rows with an explicit schema, so empty tables still have the right columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {name: [row.get(name) for row in rows] for name in schema.names}
    pq.write_table(pa.table(columns, schema=schema), path)


class BatchWriter:
    """Streams rows to one Parquet file in batches."""

    def __init__(self, path: Path, schema: pa.Schema, batch_size: int = 20000) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._schema = schema
        self._batch_size = batch_size
        self._rows: list[dict] = []
        self._writer = pq.ParquetWriter(path, schema)
        self.count = 0

    def write(self, row: dict) -> None:
        self._rows.append(row)
        if len(self._rows) >= self._batch_size:
            self._flush()

    def _flush(self) -> None:
        if not self._rows:
            return
        columns = {name: [row.get(name) for row in self._rows] for name in self._schema.names}
        self._writer.write_table(pa.table(columns, schema=self._schema))
        self.count += len(self._rows)
        self._rows = []

    def close(self) -> None:
        self._flush()
        self._writer.close()

    def __enter__(self) -> BatchWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

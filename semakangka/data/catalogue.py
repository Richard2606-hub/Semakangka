"""Data catalogue loader, query helper, and custom CSV ingestion for SemakAngka."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from semakangka.config import CATALOGUE_DIR
from semakangka.data.catalogue_builder import build_catalogue
from semakangka.schemas import TableMetadata


class DataCatalogue:
    """Manages official statistical tables and user-uploaded newsroom datasets."""

    def __init__(self, catalogue_dir: Path = CATALOGUE_DIR):
        self.catalogue_dir = Path(catalogue_dir)
        self.index_path = self.catalogue_dir / "catalogue_index.json"
        self._tables: dict[str, TableMetadata] = {}
        self._df_cache: dict[str, pd.DataFrame] = {}
        self.load_or_build()

    def load_or_build(self) -> None:
        if not self.index_path.exists():
            build_catalogue(self.catalogue_dir)
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        self._tables = {item["table_id"]: TableMetadata(**item) for item in raw}
        self._df_cache.clear()

    def list_tables(
        self,
        source: Optional[str] = None,
        domain: Optional[str] = None,
        search: Optional[str] = None,
    ) -> list[TableMetadata]:
        out = list(self._tables.values())
        if source:
            s = source.lower()
            out = [t for t in out if s in t.source.lower()]
        if domain:
            d = domain.lower()
            out = [t for t in out if d == t.domain.lower()]
        if search:
            q = search.lower()
            out = [
                t
                for t in out
                if q in t.title.lower()
                or q in t.title_ms.lower()
                or q in t.notes.lower()
                or q in t.table_id.lower()
                or any(q in tag.lower() for tag in t.tags)
            ]
        return out

    def get_metadata(self, table_id: str) -> Optional[TableMetadata]:
        return self._tables.get(table_id)

    def get_csv_path(self, table_id: str) -> Path:
        meta = self._tables[table_id]
        return self.catalogue_dir / meta.file_name

    def load_dataframe(self, table_id: str) -> pd.DataFrame:
        if table_id not in self._tables:
            raise KeyError(f"Unknown table_id: {table_id}")
        if table_id not in self._df_cache:
            path = self.get_csv_path(table_id)
            self._df_cache[table_id] = pd.read_csv(path)
        return self._df_cache[table_id].copy()

    def preview_table(self, table_id: str, limit: int = 50) -> dict[str, Any]:
        meta = self.get_metadata(table_id)
        if not meta:
            raise KeyError(f"Unknown table_id: {table_id}")
        df = self.load_dataframe(table_id)
        preview_df = df.head(limit).replace({float("nan"): None})
        return {
            "metadata": meta.model_dump(),
            "columns": list(df.columns),
            "total_rows": len(df),
            "rows": preview_df.to_dict(orient="records"),
        }

    def register_custom_csv(
        self,
        df: pd.DataFrame,
        title: str,
        source: str,
        units: str,
        domain: str = "custom",
        title_ms: Optional[str] = None,
        source_url: str = "",
        frequency: str = "annual",
        base_year: Optional[int] = None,
        notes: str = "",
        tags: Optional[list[str]] = None,
    ) -> TableMetadata:
        """Allow journalists to upload and immediately query their own CSV tables."""
        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40]
        table_id = f"custom_{slug}"
        suffix = 1
        while table_id in self._tables:
            table_id = f"custom_{slug}_{suffix}"
            suffix += 1

        file_name = f"{table_id}.csv"
        csv_path = self.catalogue_dir / file_name
        df.to_csv(csv_path, index=False)

        # Infer time, entity, and value columns
        cols = list(df.columns)
        time_col = next((c for c in cols if any(k in c.lower() for k in ("date", "year", "quarter", "period", "tahun"))), cols[0])
        num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c]) and c != time_col]
        str_cols = [c for c in cols if c not in num_cols and c != time_col]
        entity_col = str_cols[0] if str_cols else None

        periods = df[time_col].dropna().astype(str).sort_values()
        p_start = str(periods.iloc[0]) if not periods.empty else "unknown"
        p_end = str(periods.iloc[-1]) if not periods.empty else "unknown"
        geogs = sorted(df[entity_col].dropna().astype(str).unique().tolist())[:50] if entity_col else ["Custom"]

        meta = TableMetadata(
            table_id=table_id,
            title=title,
            title_ms=title_ms or title,
            source=source,
            source_url=source_url or "local://custom-upload",
            domain=domain,
            units=units,
            frequency=frequency if frequency in ("monthly", "quarterly", "annual", "biennial") else "annual",
            base_year=base_year,
            price_basis="rate",
            period_start=p_start,
            period_end=p_end,
            geography=geogs,
            columns=cols,
            value_columns=num_cols or cols[-1:],
            entity_column=entity_col,
            time_column=time_col,
            notes=notes or "User-uploaded newsroom dataset.",
            file_name=file_name,
            row_count=len(df),
            tags=tags or [domain, "custom"],
        )
        self._tables[table_id] = meta
        self._df_cache[table_id] = df.copy()
        self.index_path.write_text(
            json.dumps([m.model_dump() for m in self._tables.values()], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return meta


_CATALOGUE_SINGLETON: Optional[DataCatalogue] = None


def get_catalogue() -> DataCatalogue:
    global _CATALOGUE_SINGLETON
    if _CATALOGUE_SINGLETON is None:
        _CATALOGUE_SINGLETON = DataCatalogue()
    return _CATALOGUE_SINGLETON

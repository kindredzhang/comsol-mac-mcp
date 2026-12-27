"""SQLite FTS5 indexing & BM25 search over local installed COMSOL official PDF manuals."""

from __future__ import annotations

import re
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any

from .discovery import find_comsol_bin
from .protocol import ComsolMCPError, E_MANUAL_INDEX_ERROR

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _find_pdftotext() -> str | None:
    found = shutil.which("pdftotext")
    if found:
        return found
    for cand in ("/opt/homebrew/bin/pdftotext", "/usr/local/bin/pdftotext", "/usr/bin/pdftotext"):
        if Path(cand).exists():
            return cand
    return None


def _default_pdf_root() -> Path | None:
    comsol_bin = find_comsol_bin()
    if not comsol_bin:
        return None
    root = comsol_bin.parent.parent
    for candidate in (
        root / "doc" / "pdf",
        Path(str(root).replace("/multiphysics", "/Multiphysics")) / "doc" / "pdf",
        Path(str(root).replace("/Multiphysics", "/multiphysics")) / "doc" / "pdf",
    ):
        if candidate.is_dir():
            return candidate
    return None


def _sanitize_fts_query(query: str) -> str:
    tokens = _TOKEN_RE.findall(query or "")
    if not tokens:
        return ""
    # Quote each alphanumeric/underscore token so FTS5 never fails on '.', '(', ')', '-', etc.
    return " ".join(f'"{t}"' for t in tokens[:12])


class ManualSearchEngine:
    """Persistent SQLite FTS5 search engine over COMSOL's installed PDF documentation."""

    def __init__(self, pdf_root: Path | None = None, db_path: Path | None = None) -> None:
        self._pdf_root = pdf_root if pdf_root is not None else _default_pdf_root()
        default_db = Path.home() / ".cache" / "comsol-autonomous" / "manuals_fts.sqlite3"
        self._db_path = (db_path or default_db).expanduser().resolve()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._pdftotext = _find_pdftotext()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS manuals (
                    path TEXT PRIMARY KEY,
                    module TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    mtime REAL NOT NULL,
                    size INTEGER NOT NULL,
                    pages INTEGER NOT NULL,
                    indexed_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts USING fts5(
                    module,
                    filename,
                    page_num UNINDEXED,
                    content,
                    tokenize='porter unicode61'
                )
                """
            )
            conn.commit()

    def _discover_pdfs(self, module: str = "", manual: str = "") -> list[Path]:
        if not self._pdf_root or not self._pdf_root.is_dir():
            return []
        mod_f = (module or "").strip().lower()
        man_f = (manual or "").strip().lower()
        pdfs: list[Path] = []
        for pdf in sorted(self._pdf_root.rglob("*.pdf")):
            rel_mod = pdf.parent.name
            if mod_f and mod_f not in rel_mod.lower():
                continue
            if man_f and man_f not in pdf.name.lower():
                continue
            pdfs.append(pdf)
        return pdfs

    def list_manuals(self, module: str = "") -> dict[str, Any]:
        pdfs = self._discover_pdfs(module=module)
        grouped: dict[str, list[str]] = {}
        for p in pdfs:
            grouped.setdefault(p.parent.name, []).append(p.name)

        with self._connect() as conn:
            indexed_rows = conn.execute(
                "SELECT module, filename, pages FROM manuals ORDER BY module, filename"
            ).fetchall()

        indexed_list = [
            {"module": r["module"], "filename": r["filename"], "pages": int(r["pages"])}
            for r in indexed_rows
            if not module or module.lower() in r["module"].lower()
        ]
        return {
            "pdf_root": str(self._pdf_root) if self._pdf_root else None,
            "db_path": str(self._db_path),
            "pdftotext_available": bool(self._pdftotext),
            "total_modules": len(grouped),
            "total_pdfs": len(pdfs),
            "indexed_count": len(indexed_list),
            "indexed_manuals": indexed_list,
            "modules": grouped,
        }

    def ingest_text_document(self, module: str, filename: str, pages: list[str], source_path: str | None = None) -> int:
        """Directly ingest pre-extracted pages (also used by zero-COMSOL unit tests)."""
        src = source_path or f"memory://{module}/{filename}"
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM pages_fts WHERE module = ? AND filename = ?",
                (module, filename),
            )
            conn.executemany(
                "INSERT INTO pages_fts(module, filename, page_num, content) VALUES (?, ?, ?, ?)",
                [(module, filename, idx + 1, txt or "") for idx, txt in enumerate(pages)],
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO manuals(path, module, filename, mtime, size, pages, indexed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (src, module, filename, now, sum(len(p) for p in pages), len(pages), now),
            )
            conn.commit()
        return len(pages)

    def index_manuals(
        self,
        module: str = "",
        manual: str = "",
        force: bool = False,
        max_files: int = 20,
    ) -> dict[str, Any]:
        """Extract and index PDF manuals into SQLite FTS5 page by page via pdftotext."""
        if not self._pdftotext:
            raise ComsolMCPError(
                E_MANUAL_INDEX_ERROR,
                "pdftotext executable not found.",
                hint="Install poppler (e.g. 'brew install poppler') to index local COMSOL PDF manuals.",
            )
        pdfs = self._discover_pdfs(module=module, manual=manual)
        if not pdfs:
            return {
                "indexed": [],
                "skipped": [],
                "errors": [],
                "total_matching_pdfs": 0,
                "note": "No matching COMSOL PDF manuals discovered.",
            }

        with self._connect() as conn:
            existing = {
                r["path"]: (float(r["mtime"]), int(r["size"]))
                for r in conn.execute("SELECT path, mtime, size FROM manuals").fetchall()
            }

        indexed: list[dict[str, Any]] = []
        skipped: list[str] = []
        errors: list[dict[str, str]] = []
        t0 = time.monotonic()

        for pdf in pdfs[: max(1, int(max_files))]:
            st = pdf.stat()
            pstr = str(pdf)
            prev = existing.get(pstr)
            if not force and prev is not None and abs(prev[0] - st.st_mtime) < 1e-3 and prev[1] == st.st_size:
                skipped.append(pdf.name)
                continue
            try:
                proc = subprocess.run(
                    [self._pdftotext, str(pdf), "-"],
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=180,
                )
                if proc.returncode != 0:
                    errors.append({"file": pdf.name, "error": (proc.stderr or "pdftotext failed").strip()[:300]})
                    continue
                raw_pages = proc.stdout.split("\f")
                # Drop trailing empty split after final form-feed
                if raw_pages and not raw_pages[-1].strip():
                    raw_pages = raw_pages[:-1]
                pages = [re.sub(r"[ \t]+", " ", p).strip() for p in raw_pages]
                mod_name = pdf.parent.name
                n_pages = self.ingest_text_document(mod_name, pdf.name, pages, source_path=pstr)
                # Store actual file stat mtime/size so subsequent runs skip unchanged PDFs
                with self._connect() as conn:
                    conn.execute(
                        "UPDATE manuals SET mtime = ?, size = ? WHERE path = ?",
                        (st.st_mtime, st.st_size, pstr),
                    )
                    conn.commit()
                indexed.append({"module": mod_name, "filename": pdf.name, "pages": n_pages})
            except Exception as exc:
                errors.append({"file": pdf.name, "error": str(exc)[:300]})

        return {
            "db_path": str(self._db_path),
            "indexed": indexed,
            "skipped": skipped,
            "errors": errors,
            "total_matching_pdfs": len(pdfs),
            "wall_seconds": round(time.monotonic() - t0, 2),
        }

    def search(
        self,
        query: str,
        module: str = "",
        manual: str = "",
        max_hits: int = 8,
        auto_index_core: bool = True,
    ) -> dict[str, Any]:
        """Search indexed PDF pages with BM25 ranking; auto-indexes core PRM on first use."""
        q_clean = (query or "").strip()
        if not q_clean:
            raise ComsolMCPError(E_MANUAL_INDEX_ERROR, "Search query must be non-empty.")

        with self._connect() as conn:
            total_indexed = int(conn.execute("SELECT COUNT(*) FROM manuals").fetchone()[0])

        auto_indexed_info = None
        if total_indexed == 0 and auto_index_core and self._pdftotext and self._pdf_root:
            core_pdfs = self._discover_pdfs(
                module="COMSOL_Multiphysics",
                manual="COMSOL_ProgrammingReferenceManual.pdf",
            )
            if core_pdfs:
                auto_indexed_info = self.index_manuals(
                    module="COMSOL_Multiphysics",
                    manual="COMSOL_ProgrammingReferenceManual.pdf",
                    force=False,
                    max_files=1,
                )

        fts_expr = _sanitize_fts_query(q_clean)
        limit = max(1, min(int(max_hits), 50))
        hits: list[dict[str, Any]] = []
        used_mode = "fts5_bm25"

        if fts_expr:
            sql_parts = [
                "SELECT module, filename, page_num, bm25(pages_fts) AS score, "
                "snippet(pages_fts, 3, '[', ']', ' ... ', 28) AS snippet "
                "FROM pages_fts WHERE pages_fts MATCH ?"
            ]
            params: list[Any] = [fts_expr]
            if module:
                sql_parts.append("AND lower(module) LIKE ?")
                params.append(f"%{module.lower()}%")
            if manual:
                sql_parts.append("AND lower(filename) LIKE ?")
                params.append(f"%{manual.lower()}%")
            sql_parts.append("ORDER BY score LIMIT ?")
            params.append(limit)
            try:
                with self._connect() as conn:
                    rows = conn.execute(" ".join(sql_parts), params).fetchall()
                hits = [
                    {
                        "module": r["module"],
                        "manual": r["filename"],
                        "page": int(r["page_num"]),
                        "score": round(float(r["score"]), 4),
                        "snippet": re.sub(r"\s+", " ", r["snippet"] or "").strip(),
                    }
                    for r in rows
                ]
            except sqlite3.OperationalError:
                hits = []

        # Substring fallback if FTS returned nothing or query contained non-token symbols
        if not hits:
            used_mode = "substring_fallback"
            like_sql = (
                "SELECT module, filename, page_num, content FROM pages_fts "
                "WHERE lower(content) LIKE ?"
            )
            like_params: list[Any] = [f"%{q_clean.lower()}%"]
            if module:
                like_sql += " AND lower(module) LIKE ?"
                like_params.append(f"%{module.lower()}%")
            if manual:
                like_sql += " AND lower(filename) LIKE ?"
                like_params.append(f"%{manual.lower()}%")
            like_sql += " LIMIT ?"
            like_params.append(limit)
            with self._connect() as conn:
                rows = conn.execute(like_sql, like_params).fetchall()
            for r in rows:
                content = r["content"] or ""
                idx = content.lower().find(q_clean.lower())
                start = max(0, idx - 100) if idx >= 0 else 0
                end = min(len(content), start + 280)
                hits.append(
                    {
                        "module": r["module"],
                        "manual": r["filename"],
                        "page": int(r["page_num"]),
                        "score": None,
                        "snippet": re.sub(r"\s+", " ", content[start:end]).strip(),
                    }
                )

        result: dict[str, Any] = {
            "query": q_clean,
            "fts_expression": fts_expr,
            "search_mode": used_mode,
            "hit_count": len(hits),
            "hits": hits,
            "db_path": str(self._db_path),
        }
        if auto_indexed_info is not None:
            result["auto_indexed"] = auto_indexed_info
        return result

"""Tests for helpers/metadata_io.py."""
from __future__ import annotations

import os

import pandas as pd
import pytest

from metadata_io import (detect_delimiter, find_metadata_path,
                            list_sheets, read_metadata_any,
                            resolve_project_metadata,
                            write_metadata_any)


# ── read/write round-trips for every supported extension ─────────

class TestRoundTripCSV:
    def test_csv_round_trip_preserves_shape(self, tmp_path):
        df = pd.DataFrame({"Mouse": ["A", "B", "C"],
                             "Group": ["WT", "WT", "KO"]})
        p = tmp_path / "_metadata.csv"
        write_metadata_any(df, p)
        assert p.exists()
        back = read_metadata_any(p)
        assert list(back.columns) == list(df.columns)
        assert list(back["Mouse"]) == list(df["Mouse"])
        assert list(back["Group"]) == list(df["Group"])

    def test_csv_utf8_no_bom(self, tmp_path):
        df = pd.DataFrame({"col": ["a", "b"]})
        p = tmp_path / "_metadata.csv"
        write_metadata_any(df, p)
        text = p.read_text(encoding="utf-8")
        assert not text.startswith("﻿")   # BOM would trip the reader


class TestRoundTripTXT:
    def test_txt_tab_separated(self, tmp_path):
        df = pd.DataFrame({"Mouse": ["A"], "Group": ["WT"]})
        p = tmp_path / "_metadata.txt"
        write_metadata_any(df, p)
        # Must be tab-separated, not comma
        assert "\t" in p.read_text()
        assert "," not in p.read_text().split("\n")[0]

    def test_txt_round_trip(self, tmp_path):
        df = pd.DataFrame({"Mouse": ["A", "B"],
                             "Group": ["Control", "KO"],
                             "Age": [4, 8]})
        p = tmp_path / "_metadata.txt"
        write_metadata_any(df, p)
        back = read_metadata_any(p)
        assert list(back.columns) == list(df.columns)
        assert back.shape == df.shape


class TestRoundTripXLSX:
    @pytest.mark.requires_openpyxl
    def test_xlsx_round_trip(self, tmp_path):
        df = pd.DataFrame({"Mouse": ["A"], "Group": ["WT"]})
        p = tmp_path / "_metadata.xlsx"
        write_metadata_any(df, p)
        assert p.exists()
        back = read_metadata_any(p)
        assert list(back.columns) == list(df.columns)

    @pytest.mark.requires_openpyxl
    def test_xlsx_multi_sheet_read_by_name(self, tmp_path):
        from openpyxl import Workbook
        wb = Workbook()
        wb.active.title = "First"
        wb.active.append(["Mouse", "Group"])
        wb.active.append(["A", "WT"])
        ws = wb.create_sheet("Second")
        ws.append(["Mouse", "Group", "Age"])
        ws.append(["B", "KO", 8])
        p = tmp_path / "multi.xlsx"
        wb.save(p)

        first = read_metadata_any(p)                     # default
        assert list(first.columns) == ["Mouse", "Group"]
        second = read_metadata_any(p, sheet="Second")
        assert list(second.columns) == ["Mouse", "Group", "Age"]

    @pytest.mark.requires_openpyxl
    def test_xlsx_multi_sheet_read_by_index(self, tmp_path):
        from openpyxl import Workbook
        wb = Workbook()
        wb.active.title = "A"
        wb.active.append(["col"]); wb.active.append(["a1"])
        for i in range(1, 4):
            ws = wb.create_sheet(f"S{i}")
            ws.append([f"col_{i}"]); ws.append([f"v_{i}"])
        p = tmp_path / "multi.xlsx"
        wb.save(p)
        assert list(read_metadata_any(p, sheet=2).columns) == ["col_2"]


# ── list_sheets ──────────────────────────────────────────────────

class TestListSheets:
    def test_csv_returns_single_none(self, tmp_path):
        p = tmp_path / "_metadata.csv"
        pd.DataFrame({"a": [1]}).to_csv(p, index=False)
        assert list_sheets(p) == [None]

    def test_txt_returns_single_none(self, tmp_path):
        p = tmp_path / "_metadata.txt"
        p.write_text("a\tb\n1\t2\n")
        assert list_sheets(p) == [None]

    @pytest.mark.requires_openpyxl
    def test_xlsx_returns_sheet_names(self, tmp_path):
        from openpyxl import Workbook
        wb = Workbook()
        wb.active.title = "Cohort_A"
        wb.create_sheet("Cohort_B")
        wb.create_sheet("Notes")
        p = tmp_path / "m.xlsx"
        wb.save(p)
        assert list_sheets(p) == ["Cohort_A", "Cohort_B", "Notes"]

    @pytest.mark.requires_openpyxl
    def test_corrupt_xlsx_returns_none_sentinel(self, tmp_path):
        """A workbook stripped of every worksheet should still return
        the single-None sentinel so the caller can branch on
        len(sheets) == 1 without a special case."""
        p = tmp_path / "empty.xlsx"
        p.write_bytes(b"not a real workbook")
        assert list_sheets(p) == [None]


# ── delimiter detection for TXT ──────────────────────────────────

class TestDetectDelimiter:
    def test_prefers_tab_when_more_tabs(self, tmp_path):
        p = tmp_path / "tab.txt"
        p.write_text("a\tb\tc\n1\t2\t3\n")
        assert detect_delimiter(p) == "\t"

    def test_falls_back_to_default_when_no_tabs(self, tmp_path):
        p = tmp_path / "comma.txt"
        p.write_text("a,b,c\n1,2,3\n")
        assert detect_delimiter(p) == ","

    def test_missing_file_returns_default(self, tmp_path):
        assert detect_delimiter(tmp_path / "nope.txt") == ","


# ── find_metadata_path precedence ────────────────────────────────

class TestFindMetadataPath:
    def test_precedence_xlsx_over_csv(self, tmp_path):
        (tmp_path / "_metadata.csv").write_text("a\n1\n")
        pd.DataFrame({"a": [1]}).to_excel(
            tmp_path / "_metadata.xlsx", index=False)
        # xlsx wins over csv
        assert os.path.basename(
            find_metadata_path(tmp_path)) == "_metadata.xlsx"

    def test_csv_wins_over_txt(self, tmp_path):
        (tmp_path / "_metadata.csv").write_text("a\n1\n")
        (tmp_path / "_metadata.txt").write_text("a\n1\n")
        assert os.path.basename(
            find_metadata_path(tmp_path)) == "_metadata.csv"

    def test_bare_metadata_csv_last_resort(self, tmp_path):
        (tmp_path / "metadata.csv").write_text("a\n1\n")
        assert os.path.basename(
            find_metadata_path(tmp_path)) == "metadata.csv"

    def test_none_when_folder_empty(self, tmp_path):
        assert find_metadata_path(tmp_path) is None

    def test_none_when_dir_missing(self, tmp_path):
        assert find_metadata_path(tmp_path / "does_not_exist") is None

    def test_returns_first_by_precedence_without_read_probe(self, tmp_path):
        """Precedence is by extension only. A corrupt _metadata.xlsx
        sitting next to a healthy _metadata.csv still wins; the caller
        is responsible for catching the read error and asking the user
        to pick a different file (the application intentionally does not
        silently skip to another candidate)."""
        (tmp_path / "_metadata.xlsx").write_bytes(b"corrupt")
        pd.DataFrame({"a": [1]}).to_csv(
            tmp_path / "_metadata.csv", index=False)
        assert os.path.basename(
            find_metadata_path(tmp_path)) == "_metadata.xlsx"


# ── resolve_project_metadata is a thin alias ─────────────────────

class TestResolveProjectMetadata:
    def test_alias_returns_same_as_find(self, tmp_path):
        pd.DataFrame({"a": [1]}).to_csv(
            tmp_path / "_metadata.csv", index=False)
        assert resolve_project_metadata(tmp_path) == \
            find_metadata_path(tmp_path)


# ── unknown extensions fall through ──────────────────────────────

class TestUnknownExtension:
    def test_falls_through_to_csv(self, tmp_path):
        """Files with a non-standard extension still get read via
        the CSV / TSV fallback chain."""
        p = tmp_path / "data.dat"
        p.write_text("a,b\n1,2\n")
        df = read_metadata_any(p)
        assert list(df.columns) == ["a", "b"]

    def test_missing_file_raises_filenotfound(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            read_metadata_any(tmp_path / "nope.csv")

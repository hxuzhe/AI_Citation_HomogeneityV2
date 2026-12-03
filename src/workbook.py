"""Build and verify a typed Excel mirror of all saved CSV result tables."""
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def export():
    directory = Path("outputs/tables")
    main = ["platform_descriptives", "platform_concentration", "pair_similarity_summary",
            "regression_performance", "classification_performance", "quality_control"]
    csvs = sorted(directory.glob("*.csv"), key=lambda p: (main.index(p.stem) if p.stem in main else len(main), p.stem))
    names = {}
    for path in csvs:
        base = path.stem
        sheet = base[:31]
        i = 2
        while sheet in names:
            sheet = f"{base[:27]}_{i}"
            i += 1
        names[sheet] = path
    xlsx = directory / "research_results.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as out:
        source = pd.DataFrame([
            ("Source", "Shashko (2026), AI Citation Patterns"),
            ("Repository", "https://github.com/danishashko/ai-citation-patterns"),
            ("Sample cycles", "2026-05-12 UTC"),
            ("Scope", "Primary sample uses marked links. All captured links are a sensitivity exercise."),
        ], columns=["Item", "Details"])
        source.to_excel(out, sheet_name="ReadMe", index=False)
        pd.DataFrame([(sheet, path.name) for sheet, path in names.items()],
                     columns=["Sheet", "CSV file"]).to_excel(out, sheet_name="Index", index=False)
        for sheet, path in names.items():
            pd.read_csv(path).to_excel(out, sheet_name=sheet, index=False)
        for ws in out.book:
            ws.freeze_panes = "B2" if ws.max_column >= 5 else "A2"
            ws.sheet_view.showGridLines = False
            ws.auto_filter.ref = ws.dimensions
            ws.row_dimensions[1].height = 25
            for cell in ws[1]:
                cell.fill = PatternFill("solid", fgColor="23435B")
                cell.font = Font(name="Arial", color="FFFFFF", bold=True, size=10)
                cell.alignment = Alignment(horizontal="center", vertical="center")
            for col in ws.iter_cols():
                header = str(col[0].value)
                width = min(92, max(14, len(header) + 3, *(len(str(c.value)) + 2 for c in col[1:250] if c.value is not None)))
                ws.column_dimensions[get_column_letter(col[0].column)].width = width
                for cell in col[1:]:
                    if cell.data_type == "f":
                        cell.data_type = "s"
                    cell.font = Font(name="Arial", color="202A35", size=10)
                    if isinstance(cell.value, float):
                        if header.endswith("_share") or header in {"share", "citation_rate", "named_citation_coverage", "source_fraction", "citation_fraction"}:
                            cell.number_format = "0.00%"
                        else:
                            cell.number_format = "0.0000"
                    if len(str(cell.value)) > width:
                        cell.alignment = Alignment(wrap_text=True, vertical="center")
                        ws.row_dimensions[cell.row].height = max(28, ws.row_dimensions[cell.row].height or 0)
    saved = load_workbook(xlsx, read_only=True, data_only=True)
    for sheet, path in names.items():
        frame = pd.read_csv(path)
        assert saved[sheet].max_row == len(frame) + 1, (sheet, len(frame), saved[sheet].max_row)
        assert list(next(saved[sheet].values)) == list(frame.columns), sheet
    saved.close()
    return pd.DataFrame([{"workbook": str(xlsx), "result_sheets": len(names)}])

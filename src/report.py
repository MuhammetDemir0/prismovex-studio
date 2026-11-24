"""Batch results and their reports: summary CSV, object CSV and a one-file HTML report.

Qt-independent. The HTML report embeds its thumbnails, so it can be e-mailed
or archived with a production lot or an experiment as a single file.
"""

from __future__ import annotations

import base64
import csv
import html
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from analysis import Calibration, Measurement, to_csv
from catalog import BY_KEY
from i18n import translate
from inspection import InspectionResult
from version import APP_NAME, APP_VERSION

THUMBNAIL_WIDTH = 320


@dataclass
class ItemResult:
    """Everything the batch learned about one input file."""

    source: Path
    output: Path | None = None
    measurement: Measurement | None = None
    inspection: InspectionResult | None = None
    thumbnail: bytes = b""            # PNG
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


@dataclass
class ReportContext:
    steps: list[Any] = field(default_factory=list)          # RecipeStep objects
    calibration: Calibration = field(default_factory=Calibration)
    measured: bool = False
    inspected: bool = False
    reference_name: str = ""
    language: str = "en"


def thumbnail_png(image: np.ndarray) -> bytes:
    height, width = image.shape[:2]
    scale = min(1.0, THUMBNAIL_WIDTH / width)
    small = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".png", small)
    return data.tobytes() if ok else b""


def _number(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)


# --------------------------------------------------------------------------- CSV

SUMMARY_FIELDS = ("file", "status", "output", "objects", "total_area", "mean_area", "median_area", "mean_diameter",
                  "mean_circularity", "area_fraction_percent", "verdict", "defects", "largest_defect_px",
                  "alignment_score", "message")


def summary_rows(items: list[ItemResult]) -> list[dict[str, str]]:
    rows = []
    for item in items:
        row = {name: "" for name in SUMMARY_FIELDS}
        row.update(file=item.source.name, status="ok" if item.ok else "error", output=item.output.name if item.output else "",
                   message=item.error)
        if item.measurement is not None:
            summary = item.measurement.summary()
            row.update(objects=str(summary["count"]), total_area=_number(summary["total_area"]),
                       mean_area=_number(summary["mean_area"]), median_area=_number(summary["median_area"]),
                       mean_diameter=_number(summary["mean_diameter"]), mean_circularity=_number(summary["mean_circularity"]),
                       area_fraction_percent=_number(summary["area_fraction"], 2))
        if item.inspection is not None:
            result = item.inspection
            row.update(verdict="PASS" if result.passed else "FAIL", defects=str(len(result.defects)),
                       largest_defect_px=str(result.largest_defect_px),
                       alignment_score="" if not np.isfinite(result.alignment_score) else _number(result.alignment_score, 4))
        rows.append(row)
    return rows


def write_summary_csv(path: Path, items: list[ItemResult], calibration: Calibration) -> Path:
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:      # BOM: opens cleanly in Excel
        writer = csv.writer(stream)
        unit = calibration.unit
        headers = [f"{name}_{unit}2" if name in ("total_area", "mean_area", "median_area") else
                   f"{name}_{unit}" if name == "mean_diameter" else name for name in SUMMARY_FIELDS]
        writer.writerow(headers)
        for row in summary_rows(items):
            writer.writerow([row[name] for name in SUMMARY_FIELDS])
    return path


def write_objects_csv(path: Path, items: list[ItemResult]) -> Path | None:
    measured = [item for item in items if item.measurement is not None]
    if not measured:
        return None
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        for index, item in enumerate(measured):
            lines = to_csv(item.measurement, {"file": item.source.name}).splitlines(keepends=True)
            stream.writelines(lines if index == 0 else lines[1:])
    return path


# --------------------------------------------------------------------------- HTML

STYLE = """
body{font-family:'Segoe UI',Arial,sans-serif;color:#1d2433;margin:32px;background:#f5f6fb}
h1{margin:0;font-size:26px} .muted{color:#5f6a82} .eyebrow{color:#395fc8;font-weight:700;font-size:12px;letter-spacing:.08em}
.cards{display:flex;gap:12px;margin:20px 0;flex-wrap:wrap}
.card{background:#fff;border:1px solid #d5dcea;border-radius:10px;padding:12px 16px;min-width:140px}
.card b{display:block;font-size:22px} table{border-collapse:collapse;width:100%;background:#fff}
th,td{border-bottom:1px solid #e3e7f1;padding:8px;text-align:left;vertical-align:top;font-size:13px}
th{background:#eef1fa} .pass{color:#1e8a4a;font-weight:700} .fail{color:#c62f2f;font-weight:700}
img{max-width:320px;border-radius:6px;border:1px solid #d5dcea} ol{margin:4px 0 0 18px;padding:0}
@media print{body{background:#fff;margin:12mm}}
"""


def write_html(path: Path, items: list[ItemResult], context: ReportContext) -> Path:
    t = lambda text: translate(text, context.language)  # noqa: E731
    e = html.escape
    processed = [item for item in items if item.ok]
    inspected = [item for item in processed if item.inspection is not None]
    passed = sum(1 for item in inspected if item.inspection.passed)
    objects = sum(len(item.measurement.objects) for item in processed if item.measurement is not None)
    unit = context.calibration.unit
    cards = [(t("Images"), f"{len(processed)} / {len(items)}")]
    if context.measured:
        cards.append((t("Objects"), str(objects)))
    if context.inspected:
        rate = f"{passed / len(inspected) * 100:.0f}%" if inspected else "—"
        cards.append((t("Pass rate"), f"{rate} ({passed}/{len(inspected)})"))
    steps = "".join(f"<li>{e(t(BY_KEY[step.key].label))}</li>" for step in context.steps) or f"<li>{e(t('No processing steps'))}</li>"
    scale = (f"1 px = {_number(context.calibration.units_per_pixel, 6)} {e(unit)}" if context.calibration.calibrated
             else t("Not calibrated (pixels)"))
    rows = []
    for item in items:
        cells = [f"<td><b>{e(item.source.name)}</b>" + (f"<br><span class='muted'>{e(item.output.name)}</span>" if item.output else "") + "</td>"]
        cells.append(f"<td><img alt='' src='data:image/png;base64,{base64.b64encode(item.thumbnail).decode()}'></td>"
                     if item.thumbnail else "<td></td>")
        details = []
        if item.error:
            details.append(f"<span class='fail'>{e(t('Error'))}</span>: {e(t(item.error))}")
        if item.measurement is not None:
            summary = item.measurement.summary()
            details.append(f"{e(t('Objects'))}: <b>{summary['count']}</b> · {e(t('Mean area'))}: {_number(summary['mean_area'])} {e(unit)}² · "
                           f"{e(t('Mean diameter'))}: {_number(summary['mean_diameter'])} {e(unit)} · "
                           f"{e(t('Area fraction'))}: {_number(summary['area_fraction'], 2)}%")
        if item.inspection is not None:
            result = item.inspection
            verdict = f"<span class='{'pass' if result.passed else 'fail'}'>{'PASS' if result.passed else 'FAIL'}</span>"
            reasons = "; ".join(e(t(reason["message"]).format(**{k: v for k, v in reason.items() if k != "message"})) for reason in result.reasons)
            details.append(f"{verdict} · {e(t('Defects'))}: {len(result.defects)}" + (f" · {reasons}" if reasons else ""))
        cells.append(f"<td>{'<br>'.join(details)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    body = f"""<!doctype html><html lang="{context.language}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{e(t('Batch report'))}</title><style>{STYLE}</style></head><body>
<div class="eyebrow">{e(APP_NAME.upper())} · {e(t('Batch report'))}</div>
<h1>{e(t('Batch report'))}</h1>
<p class="muted">{e(datetime.now().strftime('%Y-%m-%d %H:%M'))} · {e(APP_NAME)} {e(APP_VERSION)}</p>
<div class="cards">{''.join(f'<div class="card"><span class="muted">{e(label)}</span><b>{e(value)}</b></div>' for label, value in cards)}</div>
<p><b>{e(t('Recipe'))}</b></p><ol>{steps}</ol>
<p><b>{e(t('Scale'))}</b>: {e(scale)}{(' · <b>' + e(t('Reference')) + '</b>: ' + e(context.reference_name)) if context.inspected else ''}</p>
<table><thead><tr><th>{e(t('File'))}</th><th>{e(t('Preview'))}</th><th>{e(t('Result'))}</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></body></html>"""
    path.write_text(body, encoding="utf-8")
    return path


def write_reports(folder: Path, items: list[ItemResult], context: ReportContext) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = [write_summary_csv(folder / "summary.csv", items, context.calibration)]
    objects = write_objects_csv(folder / "objects.csv", items)
    if objects is not None:
        paths.append(objects)
    paths.append(write_html(folder / "report.html", items, context))
    return paths


__all__ = ["ItemResult", "ReportContext", "thumbnail_png", "summary_rows", "write_reports"]

# Prismovex Studio architecture

## Status

Version 0.3.0 is a self-contained desktop application and the COMP 4360
midterm submission, positioned for three markets: life-science labs
(measurement), manufacturing quality control (golden-sample inspection) and
document digitization. It is the foundation of a commercial product but not
yet a public release: no installer, code signing, automatic updates,
persisted preferences or license management (see the last section).

## Layers

```
UI (PySide6)        app.py  ·  workflows.py  ·  workbench.py  ·  ui_components.py  ·  batch_dialog.py
                         │ worker threads (Task / QThreadPool), overlays, panels
Workflows (Qt-free) analysis.py · inspection.py · metrics.py · report.py · batch.py · presets.py
                         │
Document (Qt-free)  document.py   immutable original, bounded history, regions, JSON recipes v2
                         │
Engine (Qt-free)    engine.py     validation, dispatch, ROI compositing, image I/O, histograms
                         │
Operations          operations/*.py  handlers registered per chapter  ←  catalog.py descriptors
```

Dependencies point downward only. Nothing below the UI imports Qt, so every
workflow is testable and runs unchanged in batch mode and in `--self-test`.

| Module | Responsibility |
| --- | --- |
| `catalog.py` | Declarative tool descriptors: typed parameters, odd sizes, `enabled_when`, `point_params` (seeds, page corners) |
| `operations/` | Handlers by chapter (`geometry`, `arithmetic`, `intensity` as lookup tables, `filters`, `histogram_ops`, `morphology`, `segmentation`, `color`, `restoration`, `document`) registered with `@register` / `@register_lut` |
| `engine.py` | `run_operation(image, key, values, original, roi)`: validation, handler call, output validation, region compositing |
| `document.py` | `HistoryStep(key, params, image, info, region)`, saved state, recipes (`version: 2` with optional `roi` fractions; v1 still readable) |
| `analysis.py` | `Calibration`, `AnalysisSettings`, `segment`, `measure` → `Measurement` (metrics, contours, summary, CSV, overlay) |
| `inspection.py` | `InspectionSettings`, ECC `align`, `inspect` → `InspectionResult` (verdict, defects, heat map, reasons) |
| `metrics.py` | MSE, PSNR, SSIM |
| `report.py` | `ItemResult`, `summary.csv`, `objects.csv`, one-file `report.html` |
| `batch.py` | `process_folder` with `MeasureJob` / `InspectJob`, one failure never stops a batch |
| `presets.py` | Built-in sector solutions (recipe + settings + sample) and sample location |
| `workflows.py` | `WorkflowMixin` for the window: ROI, scale line, measure, inspect, quality, corner picking, solutions |
| `workbench.py` | Measure / Inspect / Quality panels and the welcome page |
| `ui_components.py` | Styles, `PyramidItem`, `ImageView` / `SplitView` with drawing modes and overlay layers, parameter panel, histogram and curve |
| `app.py` | Main window: layout, preview / apply / history, files, recipes, batch, shortcuts |
| `i18n.py`, `diagnostics.py`, `selftest.py`, `version.py` | Translations, logging, frozen-bundle self-test, identity |

## Key contracts

* Images are 8-bit gray, BGR or BGRA up to 24 MP; handlers never modify input.
* Every parameter is validated against the catalogue (also for recipes from
  files), so a recipe cannot run unknown code or values.
* A region of interest is stored per step as image fractions. Tools run on the
  whole image (real neighbors at the edge) and only the region is replaced;
  size-changing tools ignore it and say so.
* Results shown in the UI are tied to the exact image object they were computed
  on; when the Result changes, measurements, inspections and overlays are
  dropped instead of silently describing another image.
* Worker results reach the UI through bound methods (a lambda has no receiver
  object and its queued call would be lost when the task is deleted).

## Adding a tool or a solution

Tool: descriptor in `catalog.py` → handler in the matching `operations/` module
→ Turkish strings in `i18n.py` (`tests/test_i18n.py` lists gaps) → numerical
test. The UI generates the tree entry and controls.

Solution: add a `Solution` in `presets.py` (recipe steps built with
`resolve_parameters`, optional analysis / inspection settings, sample names)
and, if needed, a generator in `make_samples.py`. The welcome page and the
Recipe menu pick it up automatically.

## Toward a commercial release

* Installer (MSIX or Inno Setup) with a folder build so LGPL Qt libraries stay
  replaceable; code signing; update channel.
* Persist preferences, calibrations and inspection programs (`QSettings` plus
  versioned JSON); per-product inspection programs for production lines.
* Opt-in crash reporting on top of the existing log; usage-based licensing.
* Camera / folder-watch input for in-line inspection; GPU paths for 20+ MP images.
* Trademark check for the product name before marketing.

# Prismovex Studio

An image analysis workbench for Windows that turns pictures into decisions:
**count and measure objects** in calibrated units, **inspect parts against a
golden sample** with a PASS / FAIL verdict, **flatten and clean photographed
documents**, and explore 64 classic image-processing tools with live preview.
Every workflow is a recipe that can run on a whole folder and produce CSV and
HTML reports.

![Prismovex Studio](src/ui_overview.png)

## Built for

| Sector | Workflow | Output |
| --- | --- | --- |
| Life-science labs, microscopy | Split touching cells or particles (watershed), measure area, perimeter, diameter, circularity, aspect ratio and mean gray in µm / mm | Table, size statistics, CSV |
| Manufacturing quality control | Align each photo to a golden sample (ECC affine), find scratches and missing features, apply PASS / FAIL rules | Verdict, located defects, heat map, lot report |
| Document digitization | Four-click perspective correction (or A4), deskew, shadow removal with Sauvola binarization | Clean, printable page |
| Education and photography | 64 tools from basics to color processing with histograms, transformation curves and PSNR / SSIM | Before / after comparison |

## Highlights

- **Start screen with guided solutions** and generated sample images: one click
  shows a complete workflow.
- **Live preview** on a background worker; Apply adds a step to an undoable
  history. A **region of interest** limits tools, measurements and inspection
  and is stored in recipes.
- **Analysis dock**: Histogram (luminance / RGB / log, s = T(r) curve),
  Measure (calibration by typing or by drawing along a scale bar), Inspect,
  Quality (PSNR, SSIM, MSE).
- **Batch**: recipe + measurement + inspection over a folder →
  `summary.csv`, `objects.csv`, one-file `report.html` with thumbnails and
  pass rate.
- Compare, Split (before/after wipe), Original, Result views with
  synchronized zoom and pan; English / Turkish; dark / light; unsaved-change
  protection; crash log in `%LOCALAPPDATA%\Prismovex\logs`.

## Run the executable

Double-click `dist/DIP_Midterm.exe`; no installation or Python is needed. The
executable is not code-signed yet, so on first start Windows SmartScreen may
show "Windows protected your PC". Choose **More info → Run anyway**.

## Run from source

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe src\app.py
```

## Test, build and package

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe src\make_samples.py
.\.venv\Scripts\python.exe src\capture_ui.py solution:count_cells
.\.venv\Scripts\python.exe src\make_readme.py
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean src\DIP_Midterm.spec
.\.venv\Scripts\python.exe src\package_submission.py
.\.venv\Scripts\python.exe tests\smoke_exe.py
```

`dist/` and the ZIP are build outputs and are not committed; publish them as
release assets. Module design: `src/ARCHITECTURE.md`. Build details:
`src/BUILD.md`.

## License

Application source © the author. Bundled third-party components are listed in
`src/THIRD_PARTY_NOTICES.md`.

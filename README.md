# Prismovex Studio

A Windows desktop workbench for digital image processing. Open an image,
preview any of 58 tools with live parameters, compare Original and Result
side by side or with a before/after split, inspect histograms and
transformation curves, then save the full-resolution result or replay the
same steps on a whole folder.

![Prismovex Studio](src/ui_overview.png)

## Highlights

- **58 tools in 10 groups**: basics, affine transforms with selectable
  interpolation, arithmetic and logic, intensity transforms, spatial filters
  and sharpening, histogram processing (equalization, CLAHE), gray-level and
  binary morphology (hit-or-miss, hole filling, convex hull, skeleton,
  thinning), segmentation (adaptive, Niblack/Sauvola, Canny, Hough, connected
  components, region growing, watershed) and color processing (HSV/HSI/Lab/
  YCrCb channels, slicing, skin tones, color edges, false color, K-means).
- **Live preview** on a background worker; the previous preview stays visible
  while the next one renders. Apply adds a step to a bounded undo history.
- **Compare, Split, Original only, Result only** with synchronized zoom and
  pan, area-averaged zoomed-out display (thin edges stay visible) and pixel
  readout for both panels.
- **Analysis**: Original/Result luminance histograms, RGB channel histograms,
  log scale and the s = T(r) curve of every point operation. Tools report
  facts such as the Otsu threshold or the number of regions.
- **Recipes and batch processing**: save the applied steps as JSON, replay them
  on another image or on every image in a folder.
- English/Turkish interface, dark/light themes, unsaved-change protection,
  crash logging to `%LOCALAPPDATA%\Prismovex\logs`.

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
.\.venv\Scripts\python.exe src\capture_ui.py
.\.venv\Scripts\python.exe src\make_readme.py
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean src\DIP_Midterm.spec
.\.venv\Scripts\python.exe src\package_submission.py
.\.venv\Scripts\python.exe tests\smoke_exe.py
```

`dist/` and the ZIP are build outputs and are not committed; publish them as
release assets. See `src/ARCHITECTURE.md` for the module
design and `src/BUILD.md` for build details.

## License

Application source © the author. Bundled third-party components are listed in
`src/THIRD_PARTY_NOTICES.md`.

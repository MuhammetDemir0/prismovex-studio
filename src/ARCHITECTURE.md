# Prismovex Studio architecture

## Status

Version 0.2.0 is a self-contained desktop application and the COMP 4360
midterm submission. It is the foundation of a commercial product but not yet a
public commercial release: it has no installer, code signing, automatic
updates, persisted preferences or license management (see "Toward a
commercial release").

## Module boundaries

| Module | Responsibility |
| --- | --- |
| `catalog.py` | Declarative tool descriptors: key, group, explanation, typed parameters (`int`, `float`, `choice`, `bool`), odd-only sizes, `enabled_when` conditions, seed picking |
| `operations/registry.py` | `register(key)` / `register_lut(key)` decorators, `Context` (the Original image) and `OperationResult` (image + info message) |
| `operations/*.py` | Handlers grouped by course chapter: `geometry`, `arithmetic`, `intensity` (point operations as 256-entry lookup tables), `filters`, `histogram_ops`, `morphology`, `segmentation`, `color`; shared pixel helpers in `common` |
| `engine.py` | Qt-free facade: parameter validation, dispatch, output validation, image I/O (EXIF orientation, 16-bit input, Unicode paths, atomic save), histograms, transfer curves |
| `document.py` | Immutable original, bounded history of `HistoryStep(key, params, image, info)`, saved/modified state, JSON recipes and replay |
| `batch.py` | Folder processing loop (Qt-free) and its progress dialog |
| `ui_components.py` | Styles, `PyramidItem` (area-averaged zoomed-out display), `ImageView`, `SplitView`, generated `ParameterPanel`, histogram and curve widgets |
| `app.py` | Main window, actions, preview/apply/export workers, prompts, shortcuts |
| `i18n.py` | English → Turkish strings; `NAMES` lists untranslated proper names |
| `diagnostics.py` | Rotating log in `%LOCALAPPDATA%\Prismovex\logs` and exception hooks |
| `selftest.py` | `DIP_Midterm.exe --self-test`: every tool and codec inside the frozen bundle |
| `version.py` | Product name and version (also stamped into the EXE) |

Dependencies point one way: `catalog` ← `operations` ← `engine` ← `document`
/ `batch` ← UI. Nothing below the UI imports Qt. `engine.validate_handlers()`
fails at import time if a catalogue entry has no handler or vice versa.

## Processing contract

* Inputs are 8-bit grayscale, BGR or BGRA arrays up to 24 megapixels; handlers
  never modify their input and return a new array (or `OperationResult`).
* `resolve_parameters` merges defaults, rejects unknown names, out-of-range,
  non-finite, non-integer and even "odd" values, and coerces types. Recipes are
  validated with the same function, so a recipe file cannot run unknown code
  or values.
* Point operations register a lookup-table builder; the same table is applied
  to the image and drawn as the s = T(r) curve.
* Binary-morphology tools binarize non-binary input with Otsu and report T.
* Arithmetic/logic use the document's Original as second operand, resized to
  the current geometry.

## Background work and UI state

One preview worker runs at a time. Every parameter change increments a serial;
only the newest finished job may be shown or committed. While a new preview is
rendering, the previous preview stays visible with an "Updating…" badge (no
flicker). Apply commits a fresh preview immediately, or waits for the job of
the current serial; it never computes on the UI thread. Export runs on its own
worker and marks the document saved only if the exported image is still the
current step. Histograms are cached per array object.

Unsaved work is protected on Open, Close image and window close; Save asks
whether a visible preview should be applied first.

## Adding a tool

1. Add an `Operation` to `OPERATIONS` in `catalog.py` (pick the group, write a
   one-line explanation, declare parameters with ranges).
2. Implement the handler in the matching `operations/` module with
   `@register("key")` (or `@register_lut` for a point operation).
3. Add Turkish strings to `i18n.py`; `tests/test_i18n.py` lists any missing one.
4. Add numerical tests to `tests/test_engine.py`.

The UI builds the tree entry and controls automatically. Do not add dynamic
third-party plugins before there is a security and API compatibility design.

## Toward a commercial release

* Ship as an installer (MSIX or Inno Setup) with a folder build so the LGPL Qt
  libraries stay replaceable; sign the EXE and installer.
* Persist preferences and recent files (`QSettings`), add an update channel
  and opt-in crash reporting built on the existing log.
* Version the recipe format (already `version: 1`) and keep migrations.
* Confirm trademark availability of the product name before marketing.

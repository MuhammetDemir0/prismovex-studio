# Build and verification

Built on Windows 11 with Python 3.13. From the project root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe src\make_samples.py         # samples/ (generated, project-owned)
.\.venv\Scripts\python.exe src\capture_ui.py solution:count_cells   # src/ui_overview.png from the real window
.\.venv\Scripts\python.exe src\make_readme.py          # README.pdf, fails if > 2 pages
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean src\DIP_Midterm.spec
.\.venv\Scripts\python.exe src\package_submission.py   # DIP_Midterm_MuhammetDemir.zip
.\.venv\Scripts\python.exe tests\smoke_exe.py          # --self-test + window from a fresh extraction
```

`requirements.txt` holds the runtime packages (`PySide6-Essentials`, NumPy,
OpenCV); `requirements-dev.txt` adds PyInstaller, ReportLab, pypdf and Pillow.
Use only PySide6-Essentials: the full PySide6 meta package pulls WebEngine,
PDF and QML modules the application never uses.

Always build with `src/DIP_Midterm.spec`, not PyInstaller's default command.
The spec keeps Qt's Visual C++ runtime, drops host ICU DLLs that can crash
QtCore at import, excludes unused native code (video I/O, QML/Quick, PDF,
networking/OpenSSL, software OpenGL, unused image-format plugins) and stamps
the Windows version resource. If a future change needs one of these pieces,
`--self-test` in the smoke test will fail and the pattern must be removed from
`UNUSED` in the spec.

Assignment names are fixed: the ZIP is `DIP_Midterm_MuhammetDemir.zip` and
contains `dist/DIP_Midterm.exe`, `src/` (including tests and build tooling),
`README.pdf` and `samples/`. The samples are also embedded in the EXE for the
welcome-screen solutions. The window title is the product name,
Prismovex Studio. No notebook is ever packaged.

Application logs and the self-test report are written to
`%LOCALAPPDATA%\Prismovex\logs\prismovex.log`.

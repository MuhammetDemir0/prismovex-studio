# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller recipe for the one-file Windows build (dist/DIP_Midterm.exe).

Build from the project root:
    .venv\\Scripts\\python.exe -m PyInstaller --noconfirm --clean src\\DIP_Midterm.spec

Besides the normal analysis this recipe
* keeps Qt's own Visual C++ runtime and drops host ICU DLLs that can clash with QtCore,
* removes large native pieces the application never loads (video I/O, QML, PDF,
  networking/TLS, the software OpenGL renderer), which shortens the one-file
  extraction at every start, and
* stamps Windows version information from ``version.py``.
``DIP_Midterm.exe --self-test`` (run by tests/smoke_exe.py) proves nothing needed was removed.
"""

import fnmatch
from pathlib import Path

import PySide6
from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct, VSVersionInfo,
)

qt_dir = Path(PySide6.__file__).resolve().parent
source_dir = Path(SPECPATH).resolve()
identity = {}
exec((source_dir / "version.py").read_text(encoding="utf-8"), identity)
version_tuple = tuple(int(part) for part in identity["APP_VERSION"].split(".")) + (0,)

a = Analysis(
    [str(source_dir / "app.py")],
    pathex=[str(source_dir)],
    binaries=[],
    # The welcome-screen solutions open these generated samples.
    datas=[(str(source_dir / "assets" / "lab.png"), "assets")]
    + [(str(path), "samples") for path in sorted((source_dir.parent / "samples").glob("*")) if path.is_file()],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "PySide6.QtNetwork", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuickWidgets", "PySide6.QtPdf",
        "PySide6.QtPdfWidgets", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtOpenGL",
        "PySide6.QtOpenGLWidgets", "PySide6.QtSvg", "PySide6.QtSvgWidgets", "PySide6.QtDBus",
        "ssl", "_ssl", "tkinter", "_tkinter", "pydoc", "reportlab", "pypdf", "PIL", "PyInstaller",
    ],
    noarchive=False,
    optimize=0,
)

# Native files that are never loaded by this application.
UNUSED = (
    "opencv_videoio_ffmpeg*.dll", "opengl32sw.dll", "qt6quick*.dll", "qt6qml*.dll", "qt6pdf*.dll",
    "qt6virtualkeyboard*.dll", "qt6network.dll", "qt6opengl*.dll", "qt6svg*.dll", "qt6dbus.dll",
    "libcrypto-*.dll", "libssl-*.dll", "_ssl.pyd", "qdirect2d.dll", "qminimal.dll",
    "qtvirtualkeyboardplugin.dll", "qsvg.dll", "qsvgicon.dll", "qpdf.dll", "qtiff.dll", "qwebp.dll",
    "qgif.dll", "qicns.dll", "qtga.dll", "qwbmp.dll",
)
# Host ICU builds (e.g. from Poppler on PATH) clash with QtCore; Python's VC
# runtime can be older than Qt's, so Qt's copy is added below instead.
CONFLICTING = ("icuuc.dll", "icudt78.dll", "vcruntime140.dll", "vcruntime140_1.dll")


def keep(entry):
    name = Path(entry[0]).name.lower()
    return name not in CONFLICTING and not any(fnmatch.fnmatch(name, pattern) for pattern in UNUSED)


a.binaries = [entry for entry in a.binaries if keep(entry)]
a.datas = [entry for entry in a.datas if not entry[0].replace("\\", "/").startswith(("PySide6/translations", "PySide6/qml"))]
for filename in ("VCRUNTIME140.dll", "VCRUNTIME140_1.dll"):
    runtime = qt_dir / filename
    if not runtime.is_file():
        raise FileNotFoundError(runtime)
    a.binaries.append((filename, str(runtime), "BINARY"))

version_info = VSVersionInfo(
    ffi=FixedFileInfo(filevers=version_tuple, prodvers=version_tuple),
    kids=[
        StringFileInfo([StringTable("040904B0", [
            StringStruct("CompanyName", "Prismovex"),
            StringStruct("FileDescription", identity["APP_NAME"]),
            StringStruct("FileVersion", identity["APP_VERSION"]),
            StringStruct("InternalName", "DIP_Midterm"),
            StringStruct("OriginalFilename", "DIP_Midterm.exe"),
            StringStruct("ProductName", identity["APP_NAME"]),
            StringStruct("ProductVersion", identity["APP_VERSION"]),
        ])]),
        VarFileInfo([VarStruct("Translation", [0x0409, 1200])]),
    ],
)

pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, a.binaries, a.datas, [],
    name="DIP_Midterm",
    icon=str(source_dir / "assets" / "lab.ico"),
    version=version_info,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

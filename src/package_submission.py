"""Create the submission ZIP after building and verifying the EXE.

Layout required by the assignment::

    dist/DIP_Midterm.exe   the executable
    src/                   all source code (tests and build tooling included)
    README.pdf             at most two pages
    samples/               generated sample images (owned by the project)

Notebooks are never included.
"""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "DIP_Midterm_MuhammetDemir.zip"
SKIP_PARTS = {"__pycache__", ".pytest_cache"}
SKIP_SUFFIXES = {".pyc", ".ipynb"}


def source_files():
    for file in sorted((ROOT / "src").rglob("*")):
        if file.is_file() and not SKIP_PARTS & set(file.parts) and file.suffix not in SKIP_SUFFIXES:
            yield file, file.relative_to(ROOT)
    for file in sorted((ROOT / "tests").glob("*.py")):
        yield file, Path("src") / "tests" / file.name
    for name in ("requirements.txt", "requirements-dev.txt", "README.md"):
        if (ROOT / name).is_file():
            yield ROOT / name, Path("src") / name


def main():
    exe, readme = ROOT / "dist" / "DIP_Midterm.exe", ROOT / "README.pdf"
    for file in (exe, readme):
        if not file.is_file():
            raise FileNotFoundError(file)
    pages = len(PdfReader(str(readme)).pages)
    if pages > 2:
        raise ValueError(f"README.pdf has {pages} pages; the limit is 2")
    with ZipFile(ZIP, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        archive.write(exe, "dist/DIP_Midterm.exe")
        archive.write(readme, "README.pdf")
        for file, name in source_files():
            archive.write(file, name.as_posix())
        for file in sorted((ROOT / "samples").glob("*")):
            if file.is_file():
                archive.write(file, f"samples/{file.name}")
    with ZipFile(ZIP) as archive:
        names = archive.namelist()
        if archive.testzip() is not None:
            raise RuntimeError("CRC error in the submission ZIP")
    if [name for name in names if name.endswith(".exe")] != ["dist/DIP_Midterm.exe"]:
        raise RuntimeError("The ZIP must contain exactly dist/DIP_Midterm.exe")
    print(f"{ZIP} · {len(names)} entries · {ZIP.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

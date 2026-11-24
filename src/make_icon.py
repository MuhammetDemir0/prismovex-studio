"""Draw the lab's split-image and histogram identity as PNG and Windows ICO."""

from pathlib import Path

from PIL import Image, ImageDraw


ASSETS = Path(__file__).resolve().parent / "assets"
ASSETS.mkdir(exist_ok=True)
S = 512
im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(im)
d.rounded_rectangle((16, 16, 496, 496), radius=114, fill="#0D1420")
d.rounded_rectangle((72, 102, 275, 406), radius=34, fill="#1E3148", outline="#86BDEB", width=15)
d.rounded_rectangle((237, 82, 439, 426), radius=34, fill="#293153", outline="#B5A3F1", width=15)
d.ellipse((112, 147, 170, 205), fill="#E8F3FF")
d.polygon(((96, 338), (161, 254), (207, 308), (257, 225), (257, 380), (96, 380)), fill="#659FDD")
d.line(((272, 363), (403, 363)), fill="#E6EFF9", width=13)
for x, top in ((278, 270), (311, 223), (344, 248), (377, 177)):
    d.rounded_rectangle((x, top, x + 21, 354), radius=8, fill="#B5A3F1")
d.line(((220, 118), (291, 118)), fill="#E6EFF9", width=9)
d.polygon(((294, 118), (270, 103), (270, 133)), fill="#E6EFF9")
im.save(ASSETS / "lab.png")
im.save(ASSETS / "lab.ico", format="ICO", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print(ASSETS)

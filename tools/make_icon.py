"""Draw the icon of the window (src/voice_engine/app.ico). Run it again only to change the icon."""
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter

SIZE = 256
BARS = (0.28, 0.55, 0.85, 0.45, 0.68, 0.32)  # the height of each bar, as a part of the icon height

app = QGuiApplication([])
image = QImage(SIZE, SIZE, QImage.Format.Format_ARGB32)
image.fill(Qt.GlobalColor.transparent)
painter = QPainter(image)
painter.setRenderHint(QPainter.RenderHint.Antialiasing)
painter.setPen(Qt.PenStyle.NoPen)
painter.setBrush(QColor("#2563eb"))
painter.drawRoundedRect(QRectF(8, 8, SIZE - 16, SIZE - 16), 52, 52)
painter.setBrush(QColor("white"))
width, gap = 20, 12
left = (SIZE - len(BARS) * width - (len(BARS) - 1) * gap) / 2
for number, part in enumerate(BARS):
    height = part * (SIZE - 16) * 0.8
    painter.drawRoundedRect(QRectF(left + number * (width + gap), (SIZE - height) / 2, width, height), width / 2, width / 2)
painter.end()
target = Path(__file__).resolve().parents[1] / "src" / "voice_engine" / "app.ico"
assert image.save(str(target), "ICO"), "Qt cannot write the ICO file"
print(f"Saved {target}")

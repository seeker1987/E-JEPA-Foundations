"""Generate ExoStudio's compact macOS application icon."""
from __future__ import annotations

import sys
import struct
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QConicalGradient, QImage, QLinearGradient, QPainter, QPen


def main() -> None:
    output = Path(sys.argv[1])
    image = QImage(1024, 1024, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    background = QLinearGradient(0, 0, 1024, 1024)
    background.setColorAt(0, QColor("#253341"))
    background.setColorAt(1, QColor("#0b1218"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(background)
    painter.drawRoundedRect(QRectF(45, 45, 934, 934), 210, 210)

    # A planetary body with a simple terrain horizon.
    planet = QConicalGradient(QPointF(512, 526), 235)
    planet.setColorAt(0.0, QColor("#70d1c5"))
    planet.setColorAt(0.45, QColor("#247b83"))
    planet.setColorAt(0.76, QColor("#305a66"))
    planet.setColorAt(1.0, QColor("#70d1c5"))
    painter.setBrush(QBrush(planet))
    painter.setPen(QPen(QColor("#b4f4e7"), 11))
    painter.drawEllipse(QRectF(282, 296, 460, 460))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(9, 23, 31, 215))
    painter.drawEllipse(QRectF(302, 518, 420, 292))

    # Orbital/action-feedback ring.
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor("#f0a96d"), 24))
    painter.drawEllipse(QRectF(157, 339, 710, 336))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#ffe0a1"))
    painter.drawEllipse(QRectF(786, 474, 58, 58))
    painter.end()
    chunks = []
    icon_types = {16: "icp4", 32: "icp5", 64: "icp6", 128: "ic07",
                  256: "ic08", 512: "ic09", 1024: "ic10"}
    for size, chunk_type in icon_types.items():
        scaled = image.scaled(size, size, Qt.AspectRatioMode.IgnoreAspectRatio,
                              Qt.TransformationMode.SmoothTransformation)
        payload = QByteArray()
        buffer = QBuffer(payload)
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        scaled.save(buffer, "PNG")
        buffer.close()
        data = bytes(payload)
        chunks.append(chunk_type.encode("ascii") + struct.pack(">I", len(data) + 8) + data)
    body = b"".join(chunks)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"icns" + struct.pack(">I", len(body) + 8) + body)


if __name__ == "__main__":
    main()

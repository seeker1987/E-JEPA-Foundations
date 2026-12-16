"""Lightweight interactive 3D workbench viewport rendered with Qt's painter."""
from __future__ import annotations

import math

import mujoco
import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from .cad_import import CADLayer


class Viewport(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(520, 420)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.simulator = None
        self.cad_layers: list[CADLayer] = []
        self.yaw = -0.72
        self.pitch = 0.50
        self.zoom = 480.0
        self.center = np.array([0.0, 0.0, 0.08])
        self._drag: QPoint | None = None
        self._drag_button = Qt.MouseButton.LeftButton
        self._pan_offset = QPointF(0.0, 0.0)

    def set_simulator(self, simulator) -> None:
        self.simulator = simulator
        self.update()

    def add_cad_layer(self, layer: CADLayer) -> None:
        self.cad_layers.append(layer)
        self.update()

    def clear_cad_layers(self) -> None:
        self.cad_layers.clear()
        self.update()

    def fit_view(self) -> None:
        self._pan_offset = QPointF(0.0, 0.0)
        if self.cad_layers:
            points = [p for layer in self.cad_layers for p in layer.vertices]
            if points:
                values = np.asarray(points, dtype=float)
                self.center = (values.min(axis=0) + values.max(axis=0)) * 0.5
                span = max(float((values.max(axis=0) - values.min(axis=0)).max()), 0.5)
                self.zoom = min(self.width(), self.height()) * 0.72 / span
        else:
            self.center = np.array([0.0, 0.0, 0.08])
            self.zoom = 480.0
        self.update()

    def _target(self) -> np.ndarray:
        if self.simulator is not None:
            try:
                body_id = mujoco.mj_name2id(self.simulator.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
                if body_id >= 0:
                    return np.asarray(self.simulator.data.xpos[body_id], dtype=float)
            except Exception:
                pass
        return self.center

    def _project(self, point) -> tuple[QPointF, float]:
        p = np.asarray(point, dtype=float) - self._target()
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        x = cy * p[0] - sy * p[1]
        y = sy * p[0] + cy * p[1]
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        vertical = cp * p[2] - sp * y
        depth = sp * p[2] + cp * y
        origin_x = self.width() * 0.5
        origin_y = self.height() * 0.53
        return QPointF(origin_x + x * self.zoom + self._pan_offset.x(),
                       origin_y - vertical * self.zoom + self._pan_offset.y()), depth

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bg = QLinearGradient(0, 0, 0, self.height())
        bg.setColorAt(0, QColor("#141a21"))
        bg.setColorAt(1, QColor("#0b1015"))
        painter.fillRect(self.rect(), bg)
        self._draw_grid(painter)
        if self.simulator is not None:
            self._draw_sim_geometries(painter)
        for layer in self.cad_layers:
            self._draw_cad_layer(painter, layer)
        self._draw_axes(painter)
        painter.setPen(QColor("#a8b3c0"))
        painter.drawText(20, 28, "WORLD VIEW  /  LEFT-DRAG ORBIT · RIGHT-DRAG PAN · SCROLL TO ZOOM")
        time_text = "CAD reference preview" if self.cad_layers and self.simulator is None else "3D rigid body / contact preview"
        if self.simulator is not None:
            time_text = f"MuJoCo · {self.simulator.data.time:0.2f} s · {self.simulator.model.ngeom} geoms"
        painter.setPen(QColor("#6f8295"))
        painter.drawText(20, self.height() - 18, time_text)
        painter.end()

    def _draw_grid(self, painter: QPainter) -> None:
        painter.setPen(QPen(QColor("#28323c"), 1))
        extent = 5
        for value in range(-extent, extent + 1):
            a, _ = self._project((value, -extent, 0))
            b, _ = self._project((value, extent, 0))
            painter.drawLine(a, b)
            a, _ = self._project((-extent, value, 0))
            b, _ = self._project((extent, value, 0))
            painter.drawLine(a, b)
        corners = [self._project((-extent, -extent, 0))[0], self._project((extent, -extent, 0))[0],
                   self._project((extent, extent, 0))[0], self._project((-extent, extent, 0))[0]]
        painter.setPen(QPen(QColor("#596b7c"), 1.4))
        painter.drawPolygon(QPolygonF(corners))

    def _draw_axes(self, painter: QPainter) -> None:
        origin, _ = self._project((0, 0, 0))
        for point, color, label in [((0.7, 0, 0), "#e5746f", "X"),
                                    ((0, 0.7, 0), "#67b98c", "Y"),
                                    ((0, 0, 0.7), "#6eaeed", "Z")]:
            end, _ = self._project(point)
            painter.setPen(QPen(QColor(color), 2.0))
            painter.drawLine(origin, end)
            painter.drawText(end + QPointF(3, -2), label)

    @staticmethod
    def _color(rgba) -> QColor:
        color = np.clip(np.asarray(rgba, dtype=float), 0.0, 1.0)
        return QColor.fromRgbF(float(color[0]), float(color[1]), float(color[2]), float(color[3]))

    def _draw_sim_geometries(self, painter: QPainter) -> None:
        sim = self.simulator
        model, data = sim.model, sim.data
        for geom_id in range(model.ngeom):
            geom_type = int(model.geom_type[geom_id])
            if geom_type == int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue
            pos = np.asarray(data.geom_xpos[geom_id], dtype=float)
            size = np.asarray(model.geom_size[geom_id], dtype=float)
            rotation = np.asarray(data.geom_xmat[geom_id], dtype=float).reshape(3, 3)
            color = self._color(model.geom_rgba[geom_id])
            if color.alpha() == 0:
                continue
            if geom_type in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
                axis = rotation[:, 2] * float(size[1])
                first, _ = self._project(pos - axis)
                second, _ = self._project(pos + axis)
                width = max(2.0, min(26.0, float(size[0]) * self.zoom * 1.85))
                painter.setPen(QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawLine(first, second)
            elif geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
                half = size[:3]
                corners = []
                for x in (-half[0], half[0]):
                    for y in (-half[1], half[1]):
                        for z in (-half[2], half[2]):
                            corners.append(self._project(pos + rotation @ np.array([x, y, z]))[0])
                # Draw a compact translucent hull; outlines keep internal edges readable.
                painter.setPen(QPen(color.darker(120), 1.2))
                painter.setBrush(color)
                hull = QPolygonF(corners)
                painter.drawPolygon(hull)
            else:
                radius_x = max(2, float(size[0]) * self.zoom)
                radius_y = max(2, float(size[1] if len(size) > 1 and size[1] > 0 else size[0]) * self.zoom)
                point, _ = self._project(pos)
                painter.setPen(QPen(color.darker(130), 1.0))
                painter.setBrush(color)
                painter.drawEllipse(point, radius_x, radius_y)

    def _draw_cad_layer(self, painter: QPainter, layer: CADLayer) -> None:
        if layer.faces and layer.vertices:
            stride = max(1, len(layer.faces) // 6500)
            painter.setPen(QPen(QColor("#28c6b5"), 0.65))
            painter.setBrush(QColor(31, 187, 174, 52))
            for face in layer.faces[::stride]:
                points = []
                for index in face:
                    if 0 <= index < len(layer.vertices):
                        points.append(self._project(layer.vertices[index])[0])
                if len(points) >= 3:
                    painter.drawPolygon(QPolygonF(points))
        painter.setPen(QPen(QColor("#43d5c1"), 1.0))
        stride = max(1, len(layer.lines) // 12000)
        for first, second in layer.lines[::stride]:
            a, _ = self._project(first)
            b, _ = self._project(second)
            painter.drawLine(a, b)

    def mousePressEvent(self, event):
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._drag = event.position().toPoint()
            self._drag_button = event.button()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self._drag is not None:
            position = event.position().toPoint()
            delta = position - self._drag
            self._drag = position
            if self._drag_button == Qt.MouseButton.LeftButton:
                self.yaw += delta.x() * 0.008
                self.pitch = min(1.48, max(0.12, self.pitch + delta.y() * 0.006))
            else:
                self._pan_offset += QPointF(delta.x(), delta.y())
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._drag = None
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def wheelEvent(self, event):
        factor = 1.0 + event.angleDelta().y() / 1200.0
        self.zoom = min(650.0, max(18.0, self.zoom * factor))
        self.update()

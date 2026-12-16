"""ExoStudio desktop workbench (Mac-first MVP)."""
from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QScrollArea,
    QSlider, QSplitter, QTabWidget, QTableWidget, QTableWidgetItem, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from .cad_import import CADImportError, CADLayer, find_dwg_converter, load_cad_layer
from .physics import create_simulator
from .project import Project, create_project, open_project
from .viewport import Viewport


APP_NAME = "ExoStudio"
APP_VERSION = "0.2.0"

WORLD_PRESETS = {
    "Earth": (9.80665, 0.80, "1 g"),
    "Mars": (3.72076, 0.65, "0.38 g"),
    "Moon": (1.62, 0.55, "0.16 g"),
    "Europa": (1.315, 0.08, "0.13 g"),
    "Titan": (1.352, 0.25, "0.14 g"),
    "Super-Earth": (24.5166, 0.90, "2.5 g"),
}


def _button(text: str, primary: bool = False) -> QPushButton:
    button = QPushButton(text)
    button.setObjectName("primaryButton" if primary else "toolbarButton")
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    return button


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME}  ·  {APP_VERSION}")
        self.resize(1500, 980)
        self.setMinimumSize(1100, 740)
        self.setStyleSheet(self._stylesheet())
        self.settings = QSettings("E-JEPA", "ExoStudio")
        self.project: Project | None = None
        self.simulator = None
        self.running = False
        self.recording = False
        self.record_rows: list[dict[str, float]] = []
        self.action_values: dict[str, float] = {}
        self.actuator_sliders: dict[str, tuple[QSlider, QLabel, float, float]] = {}
        self.cad_layers: list[CADLayer] = []
        self.current_preset = "Mars"
        self.preset_buttons: dict[str, QPushButton] = {}
        self._preset_update_in_progress = False
        self.dirty = False
        self._build_ui()
        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._simulation_tick)
        self._set_project_enabled(False)
        self.statusBar().showMessage("Create a project or open an .exostudio workspace")

    @staticmethod
    def _stylesheet() -> str:
        return """
        QWidget { background:#11171d; color:#dce4ec; font-family:-apple-system, BlinkMacSystemFont, sans-serif; font-size:13px; }
        QMainWindow { background:#0c1116; }
        QToolBar, QStatusBar { background:#151d25; border:0; }
        QFrame#topbar { background:#151d25; border-bottom:1px solid #293541; }
        QFrame#panel { background:#151d25; border:1px solid #273440; border-radius:8px; }
        QTabWidget::pane { border:1px solid #293541; border-radius:6px; }
        QTabBar::tab { background:#151d25; padding:9px 13px; margin:2px; color:#91a3b3; }
        QTabBar::tab:selected { background:#24313e; color:#e6eef6; border-radius:5px; }
        QPushButton#toolbarButton { background:#202b35; border:1px solid #34414d; border-radius:6px; padding:8px 13px; }
        QPushButton#toolbarButton:hover { background:#2b3946; }
        QPushButton#primaryButton { background:#1e8e87; border:1px solid #31a79e; border-radius:6px; padding:8px 15px; font-weight:600; }
        QPushButton#primaryButton:hover { background:#27a49a; }
        QPushButton#presetButton { background:#202b35; border:1px solid #34414d; border-radius:6px; padding:8px 4px; min-height:40px; font-weight:600; }
        QPushButton#presetButton[selected="true"] { background:#164f4c; border:1px solid #36b4a7; color:#dffffa; }
        QDoubleSpinBox { background:#0e141a; border:1px solid #33414c; border-radius:4px; padding:5px; min-width:82px; }
        QTableWidget { background:#10161c; alternate-background-color:#151e26; gridline-color:#27343f; border:1px solid #293541; selection-background-color:#1c6664; }
        QHeaderView::section { background:#1a242d; color:#9caebe; padding:6px; border:0; border-bottom:1px solid #34414d; }
        QSlider::groove:horizontal { height:4px; background:#394955; border-radius:2px; }
        QSlider::handle:horizontal { background:#42c8b5; width:14px; margin:-5px 0; border-radius:7px; }
        QScrollArea { border:0; }
        QScrollBar:vertical { background:#10161c; width:8px; margin:0; border:0; }
        QScrollBar::handle:vertical { background:#435362; min-height:24px; border-radius:4px; }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background:transparent; }
        QLabel#muted { color:#93a4b2; }
        QLabel#sectionTitle { color:#f3f6f9; font-size:14px; font-weight:650; padding-top:5px; }
        QLabel#brand { color:#ffffff; font-size:18px; font-weight:700; letter-spacing:0.3px; }
        QLabel#badge { background:#183a38; color:#6fd8c7; border-radius:9px; padding:4px 8px; font-weight:600; }
        """

    def _build_ui(self) -> None:
        toolbar = self.addToolBar("ExoStudio")
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        for label, handler, primary in [
            ("New", self.new_project, False), ("Open", self.open_project_dialog, False),
            ("Save", self.save_project, False), ("Import CAD / DWG", self.import_cad, False),
            ("Run", self.toggle_run, True), ("Reset", self.reset_simulation, False),
            ("Fit view", lambda: self.viewport.fit_view(), False),
            ("Record", self.toggle_recording, False), ("Snapshot", self.capture_viewport, False),
        ]:
            button = _button(label, primary)
            button.clicked.connect(handler)
            toolbar.addWidget(button)
            if label == "Run":
                self.run_button = button
            elif label == "Record":
                self.record_button = button

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_design_panel())
        splitter.addWidget(self._build_view_panel())
        splitter.addWidget(self._build_sensor_panel())
        splitter.setSizes([325, 780, 335])

        self.actuator_table = QTableWidget(0, 3)
        self.actuator_table.setHorizontalHeaderLabels(["NAMED ACTION", "COMMAND", "VALUE"])
        self.actuator_table.horizontalHeader().setStretchLastSection(False)
        self.actuator_table.horizontalHeader().setDefaultSectionSize(190)
        self.actuator_table.setColumnWidth(0, 290)
        self.actuator_table.setColumnWidth(1, 420)
        self.actuator_table.setColumnWidth(2, 100)
        self.log = QTableWidget(0, 2)
        self.log.setHorizontalHeaderLabels(["TIME", "EVENT"])
        self.log.horizontalHeader().setStretchLastSection(True)
        self.bottom_tabs = QTabWidget()
        self.bottom_tabs.addTab(self.actuator_table, "Actuator controls")
        self.bottom_tabs.addTab(self.log, "Run log")
        self.bottom_tabs.setMaximumHeight(250)

        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(10)
        top = self._build_header()
        layout.addWidget(top)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.bottom_tabs)
        self.setCentralWidget(root)

    def _build_header(self) -> QWidget:
        frame = QFrame()
        frame.setObjectName("topbar")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(14, 7, 14, 7)
        brand = QLabel("◈  EXOSTUDIO  ·  EXOPLANET ROBOTICS WORKBENCH")
        brand.setObjectName("brand")
        self.project_label = QLabel("No project")
        self.project_label.setObjectName("muted")
        self.physics_badge = QLabel("MUJOCO 3D")
        self.physics_badge.setObjectName("badge")
        layout.addWidget(brand)
        layout.addStretch(1)
        layout.addWidget(self.project_label)
        layout.addSpacing(20)
        layout.addWidget(self.physics_badge)
        return frame

    def _build_design_panel(self) -> QWidget:
        self.design_tabs = QTabWidget()
        for panel, title in ((self._build_world_panel(), "World"), (self._build_robot_panel(), "Robot")):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setWidget(panel)
            self.design_tabs.addTab(scroll, title)
        return self.design_tabs

    def _build_world_panel(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        title = QLabel("WORLD CONDITIONS")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)
        hint = QLabel("SI units · right-handed · Z up")
        hint.setObjectName("muted")
        layout.addWidget(hint)

        preset_title = QLabel("PLANET PRESETS")
        preset_title.setObjectName("sectionTitle")
        layout.addWidget(preset_title)
        preset_host = QFrame()
        preset_host.setObjectName("panel")
        preset_grid = QGridLayout(preset_host)
        preset_grid.setContentsMargins(8, 8, 8, 8)
        preset_grid.setSpacing(5)
        for index, (name, (_gravity, _friction, g_label)) in enumerate(WORLD_PRESETS.items()):
            button = QPushButton(f"{name}\n{g_label}")
            button.setObjectName("presetButton")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _checked=False, preset=name: self._apply_world_preset(preset))
            preset_grid.addWidget(button, index // 2, index % 2)
            self.preset_buttons[name] = button
        layout.addWidget(preset_host)
        preset_note = QLabel("Presets set gravity and illustrative friction only; atmospheres, geology and terrain appearance are not modeled.")
        preset_note.setWordWrap(True)
        preset_note.setObjectName("muted")
        layout.addWidget(preset_note)

        gravity_frame = QFrame()
        gravity_frame.setObjectName("panel")
        gravity_form = QFormLayout(gravity_frame)
        gravity_form.setContentsMargins(10, 10, 10, 10)
        self.gravity_spins = []
        for axis, default in zip(("X", "Y", "Z"), (0.0, 0.0, -3.71)):
            spin = self._double_spin(-1000.0, 1000.0, default, 3, 0.1)
            spin.valueChanged.connect(self._custom_world_changed)
            gravity_form.addRow(f"Gravity {axis}  m/s²", spin)
            self.gravity_spins.append(spin)
        self.timestep_spin = self._double_spin(0.0001, 0.1, 0.002, 4, 0.0005)
        self.drag_spin = self._double_spin(0.0, 100.0, 0.0, 3, 0.1)
        gravity_form.addRow("Timestep  s", self.timestep_spin)
        gravity_form.addRow("Linear drag  kg/s", self.drag_spin)
        self.timestep_spin.valueChanged.connect(self._mark_dirty)
        self.drag_spin.valueChanged.connect(self._mark_dirty)
        layout.addWidget(gravity_frame)

        terrain_title = QLabel("SEEDED OBSTACLE FIELD")
        terrain_title.setObjectName("sectionTitle")
        layout.addWidget(terrain_title)
        terrain_frame = QFrame()
        terrain_frame.setObjectName("panel")
        terrain_form = QFormLayout(terrain_frame)
        terrain_form.setContentsMargins(10, 10, 10, 10)
        self.rock_count_spin = self._int_spin(0, 250, 12)
        self.seed_spin = self._int_spin(0, 2**31 - 1, 4301)
        self.radius_min_spin = self._double_spin(0.02, 3.0, 0.08, 2, 0.02)
        self.radius_max_spin = self._double_spin(0.02, 3.0, 0.24, 2, 0.02)
        for widget in (self.rock_count_spin, self.seed_spin, self.radius_min_spin, self.radius_max_spin):
            widget.valueChanged.connect(self._mark_dirty)
        terrain_form.addRow("Rock count", self.rock_count_spin)
        terrain_form.addRow("Deterministic seed", self.seed_spin)
        terrain_form.addRow("Rock radius min  m", self.radius_min_spin)
        terrain_form.addRow("Rock radius max  m", self.radius_max_spin)
        layout.addWidget(terrain_frame)

        self.friction_spin = self._double_spin(0.0, 2.0, 0.65, 2, 0.05)
        self.friction_spin.valueChanged.connect(self._custom_world_changed)
        friction_frame = QFrame()
        friction_frame.setObjectName("panel")
        friction_form = QFormLayout(friction_frame)
        friction_form.setContentsMargins(10, 10, 10, 10)
        friction_form.addRow("Kinetic friction", self.friction_spin)
        layout.addWidget(friction_frame)
        note = QLabel("Contact uses rigid spheres + Coulomb friction. Regolith flow, cohesion and sinkage are not simulated in this baseline.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        layout.addWidget(note)
        layout.addStretch(1)
        return content

    def _build_robot_panel(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        title = QLabel("ROBOT EMBODIMENT")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)
        self.robot_name_label = QLabel("No robot loaded")
        self.robot_name_label.setWordWrap(True)
        self.robot_name_label.setObjectName("muted")
        layout.addWidget(self.robot_name_label)
        browse_model = _button("Choose MJCF robot model")
        browse_model.clicked.connect(self.load_robot_model)
        layout.addWidget(browse_model)
        self.assembly_summary = QLabel("No model hierarchy loaded")
        self.assembly_summary.setObjectName("muted")
        self.assembly_summary.setWordWrap(True)
        layout.addWidget(self.assembly_summary)
        self.assembly_tree = QTreeWidget()
        self.assembly_tree.setHeaderLabels(["ASSEMBLY HIERARCHY"])
        self.assembly_tree.setMaximumHeight(280)
        self.assembly_tree.setMinimumHeight(150)
        layout.addWidget(self.assembly_tree)
        import_button = _button("Import visual CAD / DWG")
        import_button.clicked.connect(self.import_cad)
        layout.addWidget(import_button)
        clear_button = _button("Clear visual layers")
        clear_button.clicked.connect(self.clear_cad_layers)
        layout.addWidget(clear_button)
        layers_title = QLabel("VISUAL CAD LAYERS")
        layers_title.setObjectName("sectionTitle")
        layout.addWidget(layers_title)
        self.cad_list = QTableWidget(0, 1)
        self.cad_list.setHorizontalHeaderLabels(["Imported file"])
        self.cad_list.horizontalHeader().setStretchLastSection(True)
        self.cad_list.setMaximumHeight(170)
        layout.addWidget(self.cad_list)
        note = QLabel("MJCF provides robot joints, inertias, actuator limits and contact geometry. Imported CAD is shown as a review layer; it is not automatically treated as a jointed, calibrated robot.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        layout.addWidget(note)
        layout.addStretch(1)
        return content

    def _build_view_panel(self) -> QWidget:
        frame = QFrame()
        frame.setObjectName("panel")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        self.viewport = Viewport()
        layout.addWidget(self.viewport)
        return frame

    def _build_sensor_panel(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(8, 4, 2, 4)
        heading = QLabel("FIRST-PERSON TELEMETRY")
        heading.setObjectName("sectionTitle")
        layout.addWidget(heading)
        desc = QLabel("Policy-visible sensor stream · SI values")
        desc.setObjectName("muted")
        layout.addWidget(desc)
        self.sensor_table = QTableWidget(0, 2)
        self.sensor_table.setHorizontalHeaderLabels(["SENSOR", "VALUE"])
        self.sensor_table.horizontalHeader().setStretchLastSection(True)
        self.sensor_table.setColumnWidth(0, 125)
        layout.addWidget(self.sensor_table, 1)
        return content

    @staticmethod
    def _double_spin(minimum: float, maximum: float, value: float, decimals: int, step: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setValue(value)
        return spin

    @staticmethod
    def _int_spin(minimum: int, maximum: int, value: int):
        from PySide6.QtWidgets import QSpinBox
        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        return spin

    def _set_project_enabled(self, enabled: bool) -> None:
        self.design_tabs.setEnabled(enabled)
        self.run_button.setEnabled(enabled)
        self.record_button.setEnabled(enabled)

    def _mark_dirty(self, *_args) -> None:
        self.dirty = True
        if self.project:
            self.project_label.setText(f"{self.project.document.get('name', self.project.root.name)}  ·  unsaved")

    def _world_from_controls(self) -> dict:
        world = self.project.world if self.project else {
            "fields": {}, "physics": {"backend_profiles": [{}]}, "terrain": {"collision": {"parameters": {}}},
            "materials": [{"id": "loose_regolith", "friction_kinetic": 0.65}],
        }
        world.setdefault("fields", {})["gravity_m_s2"] = [spin.value() for spin in self.gravity_spins]
        world["fields"]["linear_drag_kg_s"] = self.drag_spin.value()
        world["physics"]["timestep_s"] = self.timestep_spin.value()
        collision = world.setdefault("terrain", {}).setdefault("collision", {})
        collision["kind"] = "rocks" if self.rock_count_spin.value() else "plane"
        collision["generator"] = "seeded_boulders"
        parameters = collision.setdefault("parameters", {})
        parameters.update({"rock_count": self.rock_count_spin.value(), "seed": self.seed_spin.value(),
                           "radius_range_m": [self.radius_min_spin.value(), self.radius_max_spin.value()]})
        materials = world.setdefault("materials", [{"id": "loose_regolith"}])
        if not materials:
            materials.append({"id": "loose_regolith"})
        materials[0]["friction_kinetic"] = self.friction_spin.value()
        world.setdefault("environment", {})["preset"] = self.current_preset
        world["name"] = f"{self.current_preset} Robotics Test World"
        world["id"] = f"{self.current_preset.lower().replace('-', '_')}_test_world"
        return world

    def _load_world_controls(self, world: dict) -> None:
        fields = world.get("fields", {})
        gravity = fields.get("gravity_m_s2", [0, 0, -9.81])
        for index, spin in enumerate(self.gravity_spins):
            spin.blockSignals(True)
            spin.setValue(float(gravity[index]))
            spin.blockSignals(False)
        self.timestep_spin.setValue(float(world.get("physics", {}).get("timestep_s", 0.002)))
        self.drag_spin.setValue(float(fields.get("linear_drag_kg_s", 0.0)))
        parameters = world.get("terrain", {}).get("collision", {}).get("parameters", {})
        self.rock_count_spin.setValue(int(parameters.get("rock_count", 12)))
        self.seed_spin.setValue(int(parameters.get("seed", 4301)))
        radii = parameters.get("radius_range_m", [0.08, 0.24])
        self.radius_min_spin.setValue(float(radii[0]))
        self.radius_max_spin.setValue(float(radii[1]))
        materials = world.get("materials", [])
        self.friction_spin.setValue(float(materials[0].get("friction_kinetic", 0.65)) if materials else 0.65)
        preset = world.get("environment", {}).get("preset")
        if preset not in WORLD_PRESETS and preset != "Custom":
            gravity_z = abs(float(gravity[2]))
            preset = min(WORLD_PRESETS, key=lambda name: abs(WORLD_PRESETS[name][0] - gravity_z))
        self.current_preset = preset
        self._update_preset_style()
        self.dirty = False

    def _apply_world_preset(self, name: str) -> None:
        gravity, friction, _label = WORLD_PRESETS[name]
        self.current_preset = name
        self._preset_update_in_progress = True
        self.gravity_spins[0].setValue(0.0)
        self.gravity_spins[1].setValue(0.0)
        self.gravity_spins[2].setValue(-gravity)
        self.friction_spin.setValue(friction)
        self._preset_update_in_progress = False
        self._update_preset_style()
        self._mark_dirty()
        self._event("World preset selected", f"{name} · gravity {gravity:.3f} m/s² · illustrative friction {friction:.2f}")

    def _custom_world_changed(self, *_args) -> None:
        if not self._preset_update_in_progress:
            self.current_preset = "Custom"
            self._update_preset_style()
        self._mark_dirty()

    def _update_preset_style(self) -> None:
        for name, button in self.preset_buttons.items():
            button.setProperty("selected", name == self.current_preset)
            button.style().unpolish(button)
            button.style().polish(button)

    def _populate_assembly_tree(self, model_path: Path | None) -> None:
        self.assembly_tree.clear()
        if not model_path or not model_path.is_file():
            self.assembly_summary.setText("No model hierarchy loaded")
            return
        try:
            root = ET.parse(model_path).getroot()
        except (OSError, ET.ParseError) as exc:
            self.assembly_summary.setText(f"Could not read MJCF hierarchy: {exc}")
            return
        body_count = joint_count = geom_count = 0

        def add_body(parent: QTreeWidgetItem, element: ET.Element) -> None:
            nonlocal body_count, joint_count, geom_count
            body_count += 1
            body_name = element.get("name", f"body_{body_count}")
            body_item = QTreeWidgetItem(parent, [f"▰  {body_name}"])
            for child in element:
                kind = child.tag.rsplit("}", 1)[-1]
                if kind == "body":
                    add_body(body_item, child)
                elif kind in {"joint", "freejoint"}:
                    joint_count += 1
                    joint_type = "free" if kind == "freejoint" else child.get("type", "hinge")
                    QTreeWidgetItem(body_item, [f"↻  {child.get('name', kind)} · {joint_type}"])
                elif kind == "geom":
                    geom_count += 1
                    QTreeWidgetItem(body_item, [f"◇  {child.get('name', child.get('type', 'geom'))} · {child.get('type', 'geom')}"])

        root_item = self.assembly_tree.invisibleRootItem()
        worldbody = root.find("worldbody")
        if worldbody is not None:
            for element in worldbody:
                if element.tag.rsplit("}", 1)[-1] == "body":
                    add_body(root_item, element)
        actuator = root.find("actuator")
        sensor = root.find("sensor")
        actuator_count = len(list(actuator)) if actuator is not None else 0
        sensor_count = len(list(sensor)) if sensor is not None else 0
        actuator_item = QTreeWidgetItem(root_item, [f"⚡ Actuators · {actuator_count}"])
        if actuator is not None:
            for element in list(actuator)[:80]:
                target = element.get("joint", element.get("site", "target"))
                QTreeWidgetItem(actuator_item, [f"{element.get('name', element.tag)} → {target}"])
        sensor_item = QTreeWidgetItem(root_item, [f"◉ Sensors · {sensor_count}"])
        if sensor is not None:
            for element in list(sensor)[:80]:
                QTreeWidgetItem(sensor_item, [f"{element.get('name', element.tag)} · {element.tag}"])
        self.assembly_summary.setText(
            f"{body_count} links · {joint_count} joints · {geom_count} geoms · "
            f"{actuator_count} actuators · {sensor_count} sensors"
        )
        self.assembly_tree.expandToDepth(1)

    def new_project(self) -> None:
        filename, _ = QFileDialog.getSaveFileName(self, "Create ExoStudio project", "Mars Scout.exostudio",
                                                  "ExoStudio Project (*.exostudio)")
        if not filename:
            return
        try:
            self._stop_simulation()
            self.project = create_project(filename, Path(filename).stem)
            self._apply_project()
            self._event("New project", f"Created {self.project.root}")
        except Exception as exc:
            QMessageBox.critical(self, "Could not create project", str(exc))

    def open_project_dialog(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "Open ExoStudio project", "",
                                                  "ExoStudio Project (*.exostudio *.prfproj);;All files (*)")
        if not filename:
            return
        try:
            self._stop_simulation()
            self.project = open_project(filename)
            self._apply_project()
            self._event("Project opened", str(self.project.project_file))
        except Exception as exc:
            QMessageBox.critical(self, "Could not open project", str(exc))

    def _apply_project(self) -> None:
        self._set_project_enabled(True)
        self.project_label.setText(self.project.document.get("name", self.project.root.name))
        self._load_world_controls(self.project.world)
        self.cad_layers.clear()
        self.viewport.clear_cad_layers()
        self.cad_list.setRowCount(0)
        self._restore_cad_layers()
        model_path = self.project.model_path
        if model_path and model_path.is_file():
            self.robot_name_label.setText(f"{self.project.robot.get('name', model_path.stem)}\n{model_path}")
            self._populate_assembly_tree(model_path)
        else:
            self.robot_name_label.setText("No simulation model found in this project")
            self._populate_assembly_tree(None)
        self._clear_sensor_table()
        self._rebuild_actuator_controls([])
        self._update_project_state()

    def _restore_cad_layers(self) -> None:
        if not self.project:
            return
        entries = self.project.robot.get("cad", {}).get("source_files", [])
        converted_paths = {row.get("path") for row in entries
                           if isinstance(row, dict) and row.get("license") == "derived-local-conversion"}
        for row in entries:
            if not isinstance(row, dict) or row.get("license") == "derived-local-conversion":
                continue
            relative = row.get("path")
            if not isinstance(relative, str):
                continue
            path = self.project.robot_path.parent / relative
            converted_name = f"{path.stem}.converted.dxf"
            converted_mesh = f"{path.stem}.converted.stl"
            if any(Path(candidate).name in {converted_name, converted_mesh} for candidate in converted_paths):
                continue
            try:
                layer = load_cad_layer(path, dwg_converter=self._converter_path(),
                                       freecadcmd=self.settings.value("freecadcmd", ""))
                self.cad_layers.append(layer)
                self.viewport.add_cad_layer(layer)
                index = self.cad_list.rowCount()
                self.cad_list.insertRow(index)
                self.cad_list.setItem(index, 0, QTableWidgetItem(path.name))
            except (CADImportError, OSError):
                continue
        for row in entries:
            if not isinstance(row, dict) or row.get("license") != "derived-local-conversion":
                continue
            relative = row.get("path")
            if not isinstance(relative, str):
                continue
            path = self.project.robot_path.parent / relative
            if not path.is_file():
                continue
            try:
                layer = load_cad_layer(path)
                self.cad_layers.append(layer)
                self.viewport.add_cad_layer(layer)
                index = self.cad_list.rowCount()
                self.cad_list.insertRow(index)
                self.cad_list.setItem(index, 0, QTableWidgetItem(f"{path.stem} · converted preview"))
            except (CADImportError, OSError):
                continue

    def _update_project_state(self) -> None:
        if self.project:
            self.project_label.setText(self.project.document.get("name", self.project.root.name))
            self.statusBar().showMessage(f"Project: {self.project.root}")

    def save_project(self) -> None:
        if not self.project:
            QMessageBox.information(self, "Save project", "Create or open a project first.")
            return
        try:
            self.project.world = self._world_from_controls()
            self.project.save()
            self.dirty = False
            self._update_project_state()
            self._event("Project saved", str(self.project.project_file))
        except Exception as exc:
            QMessageBox.critical(self, "Could not save project", str(exc))

    def load_robot_model(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "Choose an MJCF robot model", "",
                                                  "MuJoCo XML (*.xml *.mjcf);;All files (*)")
        if not filename:
            return
        source = Path(filename).expanduser().resolve()
        if self.project:
            destination_dir = self.project.root / "assets" / f"{source.stem}_model"
            destination_dir.mkdir(parents=True, exist_ok=True)
            try:
                root = ET.parse(source).getroot()
                shutil.copy2(source, destination_dir / source.name)
                for element in root.iter():
                    relative = element.get("file")
                    if relative:
                        asset = (source.parent / relative).resolve()
                        if asset.is_file():
                            target = destination_dir / relative
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(asset, target)
                relative_path = (destination_dir / source.name).relative_to(self.project.robot_path.parent)
                self.project.robot.setdefault("source", {})["simulation_format"] = "mjcf"
                self.project.robot["source"]["simulation_model"] = relative_path.as_posix()
                self.project.robot["name"] = source.stem
                self.dirty = True
            except (OSError, ET.ParseError) as exc:
                QMessageBox.critical(self, "Could not import MJCF", str(exc))
                return
            model_path = destination_dir / source.name
            self.robot_name_label.setText(f"{source.stem}\n{model_path}")
            self._populate_assembly_tree(model_path)
            self._event("Robot model imported", str(source))
        else:
            self.robot_name_label.setText(f"{source.stem}\n{source}")
            self._populate_assembly_tree(source)
            self._event("Robot model selected", str(source))
        self._stop_simulation()
        self._clear_sensor_table()
        self._rebuild_actuator_controls([])

    def _converter_path(self) -> str | None:
        saved = self.settings.value("dwg_converter", "")
        return saved if saved and Path(saved).exists() else None

    def import_cad(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Import CAD reference", "",
            "CAD files (*.dwg *.dxf *.obj *.stl *.step *.stp *.iges *.igs *.fcstd);;"
            "DWG drawings (*.dwg);;DXF drawings (*.dxf);;3D meshes (*.obj *.stl);;"
            "Solid CAD (*.step *.stp *.iges *.igs *.fcstd)")
        if not filename:
            return
        source = Path(filename).expanduser().resolve()
        converter = self._converter_path() or find_dwg_converter()
        freecadcmd = self.settings.value("freecadcmd", "")
        if source.suffix.lower() == ".dwg" and not converter:
            answer = QMessageBox.question(
                self, "DWG converter required",
                "DWG drawing conversion is handled by LibreDWG's dwgread command.\n\n"
                "If it is installed, select the dwgread executable. On Apple silicon, "
                "Homebrew can install it with: brew install libredwg\n\n"
                "This development/source build does not include a converter. The standalone "
                "app bundle includes LibreDWG and its license/source archive.",
                QMessageBox.StandardButton.Open | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Open)
            if answer != QMessageBox.StandardButton.Open:
                return
            executable, _ = QFileDialog.getOpenFileName(self, "Select LibreDWG dwgread executable")
            if not executable:
                return
            self.settings.setValue("dwg_converter", executable)
            converter = executable

        if source.suffix.lower() in {".step", ".stp", ".iges", ".igs", ".fcstd"} and not freecadcmd:
            try:
                load_cad_layer(source)
            except CADImportError as exc:
                if "FreeCADCmd" not in str(exc):
                    QMessageBox.critical(self, "CAD import failed", str(exc))
                    return
                answer = QMessageBox.question(
                    self, "FreeCAD conversion required",
                    "This CAD file needs FreeCADCmd to generate a mesh preview. Select the "
                    "command-line executable, or export the file to STL/OBJ in FreeCAD first.",
                    QMessageBox.StandardButton.Open | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Open)
                if answer != QMessageBox.StandardButton.Open:
                    return
                executable, _ = QFileDialog.getOpenFileName(self, "Select FreeCADCmd executable")
                if not executable:
                    return
                self.settings.setValue("freecadcmd", executable)
                freecadcmd = executable

        try:
            if self.project:
                asset_dir = self.project.root / "assets" / "cad"
                asset_dir.mkdir(parents=True, exist_ok=True)
                original = asset_dir / source.name
                shutil.copy2(source, original)
                suffix = source.suffix.lower()
                converted = (asset_dir / f"{source.stem}.converted.dxf" if suffix == ".dwg" else
                             asset_dir / f"{source.stem}.converted.stl" if suffix in {".step", ".stp", ".iges", ".igs", ".fcstd"} else None)
                layer = load_cad_layer(original, dwg_converter=converter, freecadcmd=freecadcmd,
                                       converted_path=converted)
            else:
                suffix = source.suffix.lower()
                converted = (Path(tempfile.gettempdir()) / "exostudio-imports" / f"{source.stem}.dxf" if suffix == ".dwg" else
                             Path(tempfile.gettempdir()) / "exostudio-imports" / f"{source.stem}.stl" if suffix in {".step", ".stp", ".iges", ".igs", ".fcstd"} else None)
                layer = load_cad_layer(source, dwg_converter=converter, freecadcmd=freecadcmd,
                                       converted_path=converted)
            self.cad_layers.append(layer)
            self.viewport.add_cad_layer(layer)
            row = self.cad_list.rowCount()
            self.cad_list.insertRow(row)
            self.cad_list.setItem(row, 0, QTableWidgetItem(source.name))
            self._register_cad_source(source, layer)
            self._event("CAD layer imported", f"{source.name}: {len(layer.vertices)} vertices, {len(layer.lines)} edges")
            self.statusBar().showMessage(f"Imported {source.name} as a visual reference layer", 6000)
        except (CADImportError, OSError) as exc:
            QMessageBox.critical(self, "CAD import failed", str(exc))

    def _register_cad_source(self, original: Path, layer: CADLayer) -> None:
        if not self.project:
            return
        try:
            rel = original.relative_to(self.project.robot_path.parent).as_posix()
        except ValueError:
            return
        cad = self.project.robot.setdefault("cad", {"status": "partial", "source_files": []})
        cad["status"] = "partial"
        rows = cad.setdefault("source_files", [])
        source_format = original.suffix.lower().lstrip(".")
        source_format = {"stp": "step", "igs": "iges"}.get(source_format, source_format)
        if not any(row.get("path") == rel for row in rows):
            rows.append({"format": source_format, "path": rel, "license": "user-supplied"})
        if layer.display_path != original:
            converted = layer.display_path.relative_to(self.project.robot_path.parent).as_posix()
            if not any(row.get("path") == converted for row in rows):
                converted_format = layer.display_path.suffix.lower().lstrip(".")
                rows.append({"format": converted_format, "path": converted, "license": "derived-local-conversion"})
        self.dirty = True

    def clear_cad_layers(self) -> None:
        self.cad_layers.clear()
        self.viewport.clear_cad_layers()
        self.cad_list.setRowCount(0)
        if self.project:
            self.project.robot.setdefault("cad", {}).setdefault("source_files", []).clear()
            if self.project.robot["cad"].get("assembly_file") is None:
                self.project.robot["cad"]["status"] = "not_available"
            self.dirty = True

    def _start_simulation(self) -> bool:
        if not self.project:
            QMessageBox.information(self, "Run simulation", "Create or open a project first.")
            return False
        model_path = self.project.model_path
        if not model_path or not model_path.is_file():
            QMessageBox.warning(self, "Robot model missing", "Choose a valid MJCF robot model on the Robot tab.")
            return False
        try:
            self.simulator = create_simulator(model_path, self._world_from_controls())
            self.simulator.reset()
            self.viewport.set_simulator(self.simulator)
            self._rebuild_actuator_controls(list(self.simulator.actuator_names))
            self._update_sensors()
            self._event("Simulation started", f"MuJoCo · {self.simulator.model.nbody} bodies · {self.simulator.model.ngeom} geoms")
            return True
        except Exception as exc:
            QMessageBox.critical(self, "Could not compile world", str(exc))
            self.simulator = None
            return False

    def toggle_run(self) -> None:
        if self.running:
            self.running = False
            self.timer.stop()
            self.run_button.setText("Run")
            self.statusBar().showMessage("Simulation paused")
            return
        if self.simulator is None and not self._start_simulation():
            return
        self.running = True
        self.timer.start()
        self.run_button.setText("Pause")
        self.statusBar().showMessage("Simulation running · deterministic world seed")

    def _simulation_tick(self) -> None:
        if not self.simulator:
            return
        try:
            self.simulator.step(self.action_values, substeps=8)
            self._update_sensors()
            self.viewport.update()
            if self.recording:
                row = {"time_s": float(self.simulator.data.time)}
                for name in self.simulator.actuator_names:
                    row[f"action.{name}"] = float(self.action_values.get(name, 0.0))
                for name, values in self.simulator.sensors().items():
                    for index, value in enumerate(values):
                        row[f"sensor.{name}.{index}"] = float(value)
                self.record_rows.append(row)
        except Exception as exc:
            self.timer.stop()
            self.running = False
            self.run_button.setText("Run")
            QMessageBox.critical(self, "Simulation stopped", str(exc))

    def reset_simulation(self) -> None:
        self._stop_simulation()
        if self.project and self.project.model_path and self.project.model_path.is_file():
            self._start_simulation()
            self._event("Simulation reset", "World state and sensor streams reset to initial conditions")

    def _stop_simulation(self) -> None:
        self.timer.stop() if hasattr(self, "timer") else None
        self.running = False
        if hasattr(self, "run_button"):
            self.run_button.setText("Run")
        if self.simulator:
            self.simulator.close()
        self.simulator = None
        if hasattr(self, "viewport"):
            self.viewport.set_simulator(None)

    def _rebuild_actuator_controls(self, names: list[str]) -> None:
        self.actuator_table.setRowCount(0)
        self.actuator_sliders.clear()
        self.action_values = {name: 0.0 for name in names}
        spec = self.simulator.action_spec if self.simulator else {}
        for name in names:
            row = self.actuator_table.rowCount()
            self.actuator_table.insertRow(row)
            label = QTableWidgetItem(name)
            label.setFlags(label.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.actuator_table.setItem(row, 0, label)
            bounds = spec.get(name, {}).get("control_range", (-1.0, 1.0))
            low, high = float(bounds[0]), float(bounds[1])
            if not self.simulator or not spec.get(name, {}).get("control_limited"):
                low, high = -1.0, 1.0
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(-1000, 1000)
            value_label = QLabel("0.000")
            value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            slider.valueChanged.connect(lambda value, key=name, lo=low, hi=high, output=value_label:
                                        self._set_action(key, value, lo, hi, output))
            self.actuator_table.setCellWidget(row, 1, slider)
            self.actuator_table.setCellWidget(row, 2, value_label)
            self.actuator_sliders[name] = (slider, value_label, low, high)

    def _set_action(self, name: str, value: int, low: float, high: float, label: QLabel) -> None:
        numeric = low + (value + 1000) / 2000.0 * (high - low)
        self.action_values[name] = numeric
        label.setText(f"{numeric:.3f}")

    def _clear_sensor_table(self) -> None:
        self.sensor_table.setRowCount(0)

    def _update_sensors(self) -> None:
        if not self.simulator:
            self._clear_sensor_table()
            return
        values = self.simulator.sensors()
        self.sensor_table.setRowCount(len(values))
        for row, (name, channels) in enumerate(values.items()):
            self.sensor_table.setItem(row, 0, QTableWidgetItem(name))
            text = "  ".join(f"{float(value):.3f}" for value in channels)
            self.sensor_table.setItem(row, 1, QTableWidgetItem(text))

    def toggle_recording(self) -> None:
        if not self.project:
            QMessageBox.information(self, "Record", "Create or open a project first.")
            return
        if not self.recording:
            if self.simulator is None and not self._start_simulation():
                return
            self.recording = True
            self.record_rows = []
            self.record_button.setText("Stop recording")
            if not self.running:
                self.toggle_run()
            self._event("Recording started", "Named actuator commands and sensor channels")
            return
        self.recording = False
        self.record_button.setText("Record")
        if self.running:
            self.toggle_run()
        self._save_recording()

    def _save_recording(self) -> None:
        if not self.record_rows or not self.project:
            self._event("Recording empty", "No simulation samples were captured")
            return
        out_dir = self.project.root / "runs"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output = out_dir / f"sensorimotor-{stamp}.csv"
        columns = list(self.record_rows[0])
        with output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(self.record_rows)
        metadata = {"format_version": "0.1", "project": self.project.project_file.name,
                    "world": self.project.world.get("id"), "robot": self.project.robot.get("id"),
                    "physics_backend": "mujoco", "solver_timestep_s": self.timestep_spin.value(),
                    "sample_count": len(self.record_rows), "csv": output.name,
                    "note": "Sensor/action streams are policy-visible; evaluator-only state is not logged here."}
        output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        self._event("Recording saved", f"{len(self.record_rows)} samples → {output}")

    def capture_viewport(self) -> None:
        filename, _ = QFileDialog.getSaveFileName(self, "Save viewport snapshot", "exostudio-preview.png",
                                                  "PNG image (*.png)")
        if not filename:
            return
        if self.viewport.grab().save(filename, "PNG"):
            self._event("Snapshot saved", filename)
        else:
            QMessageBox.warning(self, "Snapshot", "Could not save the viewport image.")

    def _event(self, title: str, detail: str) -> None:
        row = self.log.rowCount()
        self.log.insertRow(row)
        self.log.setItem(row, 0, QTableWidgetItem(datetime.now().strftime("%H:%M:%S")))
        self.log.setItem(row, 1, QTableWidgetItem(f"{title}  ·  {detail}"))
        self.log.scrollToBottom()

    def closeEvent(self, event):
        if self.dirty and self.project:
            answer = QMessageBox.question(
                self, "Unsaved project", "Save the current world and robot settings before closing?",
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save)
            if answer == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
            if answer == QMessageBox.StandardButton.Save:
                self.save_project()
        self._stop_simulation()
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setFont(QFont("Arial", 10))
    window = MainWindow()
    window.show()
    if not sys.argv[1:]:
        QMessageBox.information(
            window, "ExoStudio",
            "Create a new .exostudio workspace or open an existing project.\n\n"
            "The bundled hexapod template is available in every new project."
        )
    elif Path(sys.argv[1]).exists():
        try:
            window.project = open_project(sys.argv[1])
            window._apply_project()
        except Exception as exc:
            QMessageBox.critical(window, "Could not open project", str(exc))
    sys.exit(app.exec())

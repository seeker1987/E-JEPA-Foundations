# ExoStudio — Mac desktop MVP

ExoStudio is an on-device Apple-silicon workbench for assembling a robot model,
changing a small set of explicit world parameters, running MuJoCo, and recording
policy-visible actions and sensors. The package is designed for the MacBook Air
M2 / 16 GB target. The project editor and simulation do not need a cloud service.

## Build on Apple silicon

```bash
BUILD_ROOT=/private/tmp/exostudio-build \
OUT_DIR="$HOME/Applications/ExoStudio-builds" \
scripts/build_macos_app.sh
```

The script creates an isolated Python environment, builds and signs an arm64
`.app`, then packages it into a ZIP. It also attempts to create a DMG on hosts
that provide a working `hdiutil` service. The app uses a local ad-hoc signature,
not a Developer ID signature or notarization. Public distribution still needs
Developer ID signing, notarization, and license review. Unzip the archive and
move `ExoStudio.app` into Applications.

## Start a project

1. Open ExoStudio and choose **New**. Save a `.exostudio` project.
2. The project is a portable folder containing world, robot, and benchmark
   manifests plus a starter hexapod MJCF model.
3. Choose an Earth, Mars, Moon, Europa, Titan, or Super-Earth preset. It sets
   vertical gravity and an illustrative friction value. Custom gravity and
   friction remain editable.
4. Add any MuJoCo XML/MJCF robot model from the Robot tab. The assembly tree
   lists bodies, joints, geoms, actuators, and sensors found in the XML.
5. Choose **Run**, orbit the model with the left mouse button, pan with the
   right mouse button, and zoom with the scroll wheel. Set actuator commands
   in the lower table; inspect sensors in First-person telemetry.
6. **Record** saves aligned named actions and sensor readings as CSV plus run
   metadata. **Snapshot** saves the viewport as PNG. **Save** persists the
   project manifests.

## CAD and DWG

DXF, OBJ, and STL are previewed directly. DXF import scales common drawing units
to metres. STEP, IGES, and FCStd are tessellated into a review mesh through an
installed FreeCADCmd. The standalone app ZIP includes LibreDWG 0.15's `dwgread`
converter, runtime library, GPL license text, and matching upstream source
archive, so DWG preview does not need a separate install. Source installs of
the Python package can use a local LibreDWG executable; the build script accepts
`LIBREDWG_ROOT`, `LIBREDWG_COPYING`, and `LIBREDWG_SOURCE_ARCHIVE` to include it.
DWG was verified through a local DXF-to-DWG-to-DXF round trip and then loaded
into the app's CAD preview.

Imported CAD stays a visual/reference layer. ExoStudio does not infer physical
links, inertias, joints, actuator limits, collision proxies, or sensor frames
from CAD. An MJCF file provides those simulation properties today.

## Physics and rendering boundary

The current runner uses MuJoCo rigid multibody and contact mechanics with 3D
gravity, timestep, linear drag, and seeded rigid-sphere obstacles. The selected
planet preset does not create a planet surface, weather, atmosphere, geology,
or calibrated soil. Regolith deformation, granular flow, cohesion, sinkage,
thermal transfer, fluid interaction, and terrain generation are not simulated.
Friction values are illustrative rather than validated planetary measurements.

The native Qt viewport is an interactive engineering preview, not Blender or a
CAD kernel. It displays the MuJoCo model and imported visual layers; it does not
create photorealistic renders or benchmark scores. Multi-physics terrain
solvers, CAD-to-robot compilation, Blender rendering, and benchmark evaluation
are later development phases.

## Distribution and licenses

The bundle includes PySide6 Essentials/Qt, MuJoCo, NumPy, ezdxf, and application
notices. Qt for Python's community edition uses LGPLv3/GPLv3 terms depending on
the component. Preserve and comply with all bundled dependency licenses; a
commercial distributor should complete a license audit before publishing.
References: [Qt for Python licensing](https://doc.qt.io/qtforpython-6/commercial/index.html),
[MuJoCo license](https://github.com/google-deepmind/mujoco/blob/main/LICENSE),
[ezdxf license](https://github.com/mozman/ezdxf/blob/master/LICENSE), and
[PyInstaller license exception](https://github.com/pyinstaller/pyinstaller/blob/develop/doc/license.rst).

LibreDWG is included as a separate GPL-3.0-or-later executable in the
standalone ZIP with its license and corresponding source archive. Redistribution
requires GPL compliance; a commercial distributor should obtain legal review.
Source builds without the optional helper need a local converter:
[LibreDWG project](https://github.com/LibreDWG/libredwg).

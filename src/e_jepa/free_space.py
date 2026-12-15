"""Contact-free MuJoCo environment used to identify the agent's own dynamics."""

from __future__ import annotations
import xml.etree.ElementTree as ET
from .simulation import RSMEnvironment


class FreeSpaceEnvironment(RSMEnvironment):
    """M0 body with all external collision geometry removed."""

    def __init__(self, **kwargs):
        if kwargs.get("object_count", 0) != 0:
            raise ValueError("FreeSpaceEnvironment requires object_count=0")
        kwargs["object_count"] = 0
        super().__init__(**kwargs)

    def _build_xml(self) -> str:
        root = ET.fromstring(super()._build_xml())
        world = root.find("worldbody")
        if world is None:
            raise RuntimeError("MuJoCo XML is missing worldbody")
        for geom in list(world.findall("geom")):
            world.remove(geom)
        for body in list(world.findall("body")):
            if body.get("name", "").startswith("object_"):
                world.remove(body)
        return ET.tostring(root, encoding="unicode")


__all__ = ["FreeSpaceEnvironment"]

"""Read PowerPoint SmartArt from the diagram model, independent of its layout."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING
from xml.etree.ElementTree import Element, ParseError

from defusedxml.ElementTree import fromstring
from defusedxml.common import DefusedXmlException
from pptx.opc.constants import CONTENT_TYPE as CT
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn

if TYPE_CHECKING:
    from pptx.opc.package import Part
    from pptx.shapes.graphfrm import GraphicFrame

_DIAGRAM = "http://schemas.openxmlformats.org/drawingml/2006/diagram"
_D = "{" + _DIAGRAM + "}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


def diagram_part(frame: GraphicFrame) -> Part | None:
    """Resolve only the internal data model, never the drawing or style parts."""
    data = frame.element.graphicData
    if data.uri != _DIAGRAM:
        return None
    refs = data.find(f"{_D}relIds")
    if refs is None:
        return None
    rel = frame.part.rels.get(refs.get(qn("r:dm"), ""))
    if rel is None or rel.is_external or rel.reltype != RT.DIAGRAM_DATA:
        return None
    part = rel.target_part
    return part if part.content_type == CT.DML_DIAGRAM_DATA else None


def _label(point: Element) -> str:
    properties = point.find(f"{_D}prSet")
    if properties is not None and properties.get("phldr") in ("1", "true"):
        return ""
    paragraphs = []
    for paragraph in point.iterfind(f"{_D}t/{_A}p"):
        runs = []
        for child in paragraph:
            if child.tag in (f"{_A}r", f"{_A}fld"):
                runs.append(child.findtext(f"{_A}t", ""))
            elif child.tag == f"{_A}br":
                runs.append("\n")
        paragraphs.append("".join(runs))
    return "\n".join(paragraphs).strip()


def diagram_text(blob: bytes) -> str:
    """Walk parent connections in source order, emitting each label once."""
    try:
        root = fromstring(blob, forbid_dtd=True)
    except (ParseError, DefusedXmlException, LookupError, ValueError):
        # A damaged optional diagram must not hide the rest of the slide.
        return ""
    if root.tag != f"{_D}dataModel":
        return ""

    labels: dict[str, str] = {}
    for point in root.iterfind(f"{_D}ptLst/{_D}pt"):
        key = point.get("modelId")
        kind = point.get("type", "node")
        # Presentation points can duplicate labels. Keep the invisible document
        # root for sibling order, but omit presentation and transition points.
        if key and kind in ("doc", "node", "asst"):
            labels[key] = "" if kind == "doc" else _label(point)

    children: dict[str, list[tuple[int, str]]] = defaultdict(list)
    targets = set()
    for edge in root.iterfind(f"{_D}cxnLst/{_D}cxn"):
        if edge.get("type", "parOf") != "parOf":
            continue
        src, dst = edge.get("srcId", ""), edge.get("destId", "")
        if src not in labels or dst not in labels:
            continue
        order = edge.get("srcOrd", "")
        rank = int(order) if len(order) <= 10 and order.isdecimal() else 2**32
        children[src].append((rank, dst))
        targets.add(dst)

    # Iterative traversal tolerates cycles and deep diagrams. Cap indentation
    # so a chain of nodes cannot produce quadratic output.
    lines = []
    seen = set()
    roots = [key for key in labels if key not in targets]
    for start in [*roots, *labels]:
        if start in seen:
            continue
        stack = [(start, 0)]
        while stack:
            key, depth = stack.pop()
            if key in seen:
                continue
            seen.add(key)
            if label := labels[key]:
                indent = "  " * depth
                lines.append(
                    indent + "- " + label.replace("\n", "\n" + indent + "  ") + "\n"
                )
                depth = min(depth + 1, 16)
            siblings = sorted(children.get(key, ()), key=lambda item: item[0])
            stack.extend((child, depth) for _, child in reversed(siblings))
    return "".join(lines)

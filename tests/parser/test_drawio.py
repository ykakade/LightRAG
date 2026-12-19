"""Offline tests for draw.io documents through the legacy dispatcher."""

import base64
import zlib
from urllib.parse import quote

import pytest

from lightrag.parser.legacy.extractors import LegacyExtractionError, extract_text

pytestmark = pytest.mark.offline


def _compressed(xml):
    compressor = zlib.compressobj(wbits=-15)
    data = compressor.compress(quote(xml, safe="").encode()) + compressor.flush()
    return base64.b64encode(data).decode()


def test_drawio_resolves_connections_within_each_page():
    second = _compressed("""<mxGraphModel><root>
        <mxCell id="a" vertex="1" value="C++ 東京"/>
        <mxCell edge="1" source="a" target="b" value="pending"/>
    </root></mxGraphModel>""")
    document = f"""<mxfile>
      <diagram name="Orders"><mxGraphModel><root>
        <mxCell id="0"/><mxCell id="1" parent="0" value="Layer"/>
        <mxCell id="e" edge="1" source="a" target="b" value="writes"/>
        <object id="a" label="Order&lt;br&gt;API" secret="omit">
          <mxCell vertex="1" style="html=1;"/>
        </object>
        <mxCell id="b" vertex="1" value="DB &amp; Cache"/>
        <mxCell vertex="1" parent="e" value="HTTPS"/>
      </root></mxGraphModel></diagram>
      <diagram name="Empty"><mxGraphModel><root/></mxGraphModel></diagram>
      <diagram name="Clients">{second}</diagram>
    </mxfile>"""
    assert extract_text(document.encode(), ".DRAWIO") == (
        "Orders\nOrder API\nDB & Cache\nOrder API -> DB & Cache (writes / HTTPS)"
        "\n\nClients\nC++ 東京\npending"
    )


def test_drawio_standalone_model_preserves_plain_labels():
    model = b"""<mxGraphModel><root>
      <UserObject id="x" label="List&lt;Item&gt;"><mxCell vertex="1"/></UserObject>
      <mxCell id="y" vertex="1" value="Queue"/>
      <mxCell edge="1" source="x" target="y" style="endArrow=none;"/>
    </root></mxGraphModel>"""
    assert extract_text(model, "drawio") == "List<Item>\nQueue\nList<Item> -- Queue"


@pytest.mark.parametrize(
    "document",
    [
        b"<other/>",
        b"<mxfile><diagram>!!!</diagram></mxfile>",
        b"<!DOCTYPE mxGraphModel><mxGraphModel><root/></mxGraphModel>",
        b"<mxfile><diagram><mxGraphModel/></diagram></mxfile>",
        b"<mxfile><diagram>" + base64.b64encode(b"broken") + b"</diagram></mxfile>",
    ],
)
def test_drawio_rejects_invalid_input(document):
    with pytest.raises(LegacyExtractionError, match="draw.io"):
        extract_text(document, "drawio")


def test_drawio_pages_share_inflation_limit(monkeypatch):
    from lightrag.parser.legacy import drawio

    xml = "<mxGraphModel><root/></mxGraphModel>"
    page = f"<diagram>{_compressed(xml)}</diagram>"
    monkeypatch.setattr(drawio, "_MAX_INFLATED_BYTES", len(quote(xml, safe="")))
    assert extract_text(f"<mxfile>{page}</mxfile>".encode(), "drawio") == ""
    with pytest.raises(LegacyExtractionError, match="limit"):
        extract_text(f"<mxfile>{page}{page}</mxfile>".encode(), "drawio")


def test_drawio_limits_repeated_endpoint_text(monkeypatch):
    from lightrag.parser.legacy import drawio

    monkeypatch.setattr(drawio, "_MAX_OUTPUT_CHARS", 40)
    model = b"""<mxGraphModel><root>
      <mxCell id="x" vertex="1" value="Long endpoint"/>
      <mxCell edge="1" source="x" target="x"/>
    </root></mxGraphModel>"""
    with pytest.raises(LegacyExtractionError, match="text limit"):
        extract_text(model, "drawio")

"""Extract a single email body without indexing MIME resources or attachments."""

from __future__ import annotations

from collections.abc import Iterator
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from html.parser import HTMLParser


class _BodyText(HTMLParser):
    """Keep inline text together and separate block elements in HTML mail."""

    _blocks = frozenset(
        "address article blockquote br div h1 h2 h3 h4 h5 h6 hr li p pre section td th tr".split()
    )

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skip:
            return
        if tag in ("head", "style", "script", "template"):
            self._skip = tag
        elif tag in self._blocks:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == self._skip:
            self._skip = None
        elif not self._skip and tag in self._blocks:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)

    def text(self) -> str:
        lines = "".join(self.parts).splitlines()
        return "\n".join(line.strip() for line in lines if line.strip())


def _body_parts(part: EmailMessage) -> Iterator[EmailMessage]:
    # walk() would descend into attached messages. Even without an explicit
    # disposition, a named text file is a resource, not a body candidate.
    if part.is_attachment() or part.get_filename() is not None:
        return
    kind = part.get_content_type()
    if kind in ("text/plain", "text/html"):
        yield part
    elif kind == "multipart/related":
        # Only the designated root represents the message. Other children
        # can be text resources, even when they carry no filename.
        start = part.get_param("start")
        for child in part.iter_parts():
            if not start or child.get("Content-ID") == start:
                yield from _body_parts(child)
                break
    elif kind == "multipart/alternative":
        # Prefer plain text only among alternatives. In multipart/mixed a
        # later plain inline part must not displace an earlier HTML body.
        candidates = (
            leaf for child in part.iter_parts() for leaf in _body_parts(child)
        )
        yield from sorted(
            candidates, key=lambda leaf: leaf.get_content_type() != "text/plain"
        )
    elif kind.startswith("multipart/"):
        for child in part.iter_parts():
            yield from _body_parts(child)


def extract_email(data: bytes) -> str:
    message = BytesParser(policy=policy.default).parsebytes(data)
    if not message.keys() or message.defects:
        raise ValueError("Malformed email headers or MIME structure")

    for part in _body_parts(message):
        encoding = part.get("Content-Transfer-Encoding", "7bit").strip().lower()
        if encoding not in {"7bit", "8bit", "binary", "base64", "quoted-printable"}:
            raise ValueError("Unsupported email body encoding")
        payload = part.get_payload(decode=True)
        if part.defects:
            raise ValueError("Malformed email body encoding")
        charset = part.get_content_charset() or "utf-8"
        try:
            body = payload.decode(charset).strip()
        except (LookupError, UnicodeError) as exc:
            raise ValueError("Cannot decode email body with its charset") from exc
        if part.get_content_type() == "text/html":
            parser = _BodyText()
            parser.feed(body)
            parser.close()
            body = parser.text()
        # Some senders include an empty text/plain placeholder.
        if body:
            break
    else:
        raise ValueError("Email has no usable plain text or HTML body")

    headers = []
    for name in ("Subject", "From", "To", "Cc", "Date"):
        if value := message.get(name):
            headers.append(f"{name}: {value}")
    return "\n".join(headers) + "\n\n" + body if headers else body

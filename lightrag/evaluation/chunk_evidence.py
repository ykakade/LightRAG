"""Compare passage containment across chunking settings on labeled source text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from lightrag.chunker import chunking_by_fixed_token, chunking_by_recursive_character
from lightrag.constants import (
    MAX_R_SEPARATOR_CHARS,
    MAX_R_SEPARATORS,
    MIN_CHUNK_TOKEN_SIZE,
)
from lightrag.exceptions import ChunkTokenLimitExceededError
from lightrag.utils import (
    TiktokenTokenizer,
    Tokenizer,
    enforce_chunk_token_limit_before_embedding,
)


class _Input(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


class Passage(_Input):
    start: int = Field(ge=0)
    quote: str = Field(min_length=1)


Name = Annotated[str, Field(min_length=1)]


class Document(_Input):
    text: str
    evidence: dict[Name, Passage] = Field(min_length=1)

    @model_validator(mode="after")
    def check_offsets(self):
        for name, passage in self.evidence.items():
            if not passage.quote.strip() or not self.text.startswith(
                passage.quote, passage.start
            ):
                raise ValueError(f"{name}: expected nonblank quote at supplied offset")
        return self


class Window(_Input):
    chunk_token_size: int = Field(ge=MIN_CHUNK_TOKEN_SIZE)
    chunk_overlap_token_size: int = Field(ge=0)

    @model_validator(mode="after")
    def check_overlap(self):
        if self.chunk_overlap_token_size >= self.chunk_token_size:
            raise ValueError("overlap must be smaller than the window")
        return self


class Fixed(Window):
    strategy: Literal["fixed_token"]
    split_by_character: str | None = Field(default=None, min_length=1)


class Recursive(Window):
    strategy: Literal["recursive_character"]
    separators: list[Annotated[str, Field(max_length=MAX_R_SEPARATOR_CHARS)]] | None = (
        Field(default=None, min_length=1, max_length=MAX_R_SEPARATORS)
    )


class Experiment(_Input):
    baseline: Name
    profiles: dict[
        Name, Annotated[Fixed | Recursive, Field(discriminator="strategy")]
    ] = Field(min_length=1)
    documents: dict[Name, Document] = Field(min_length=1)
    embedding_window: Window | None = None

    @model_validator(mode="after")
    def check_baseline(self):
        if self.baseline not in self.profiles:
            raise ValueError("baseline must name a profile")
        return self


def _measure(doc: Document, chunks: list[dict]) -> dict:
    # Hard-split children of overlapping parents can arrive out of source order.
    spans = []
    for chunk in chunks:
        span = chunk.get("_source_span")
        if not span or doc.text[span["start"] : span["end"]] != chunk["content"]:
            raise ValueError("chunk has no exact source span")
        spans.append((span["start"], span["end"], chunk["chunk_order_index"]))
    spans.sort()
    covered_end = repeated = 0
    for start, end, _ in spans:
        repeated += max(0, min(end, covered_end) - start)
        covered_end = max(covered_end, end)

    # Among windows starting before each passage, only the furthest end
    # matters. One sweep handles nested labels and arbitrarily high overlap.
    matches = {}
    cursor = 0
    best = None
    for name, passage in sorted(doc.evidence.items(), key=lambda pair: pair[1].start):
        while cursor < len(spans) and spans[cursor][0] <= passage.start:
            if best is None or spans[cursor][1] > best[1]:
                best = spans[cursor]
            cursor += 1
        end = passage.start + len(passage.quote)
        intact = best is not None and best[1] >= end
        matches[name] = {
            "start": passage.start,
            "end": end,
            "chunk_index": best[2] if intact else None,
            "chunk_span": list(best[:2]) if intact else None,
            "prefix_chars": max(0, min(best[1], end) - passage.start) if best else 0,
        }
    return {
        "chunks": len(chunks),
        "tokens": sum(c["tokens"] for c in chunks),
        "repeated_chars": repeated,
        "evidence": matches,
    }


def compare(experiment: Experiment, tokenizer: Tokenizer) -> dict:
    """Score each label once and identify changes against the named baseline."""
    results = {}
    baseline = None
    total = sum(len(doc.evidence) for doc in experiment.documents.values())
    for name in dict.fromkeys([experiment.baseline, *experiment.profiles]):
        profile = experiment.profiles[name]
        params = profile.model_dump(exclude={"strategy"})
        documents = {}
        hits = set()
        for key, doc in experiment.documents.items():
            if isinstance(profile, Fixed):
                chunks = chunking_by_fixed_token(
                    tokenizer, doc.text, _emit_source_span=True, **params
                )
            else:
                chunks = chunking_by_recursive_character(tokenizer, doc.text, **params)
            if window := experiment.embedding_window:
                chunks = enforce_chunk_token_limit_before_embedding(
                    chunks,
                    tokenizer,
                    window.chunk_token_size,
                    overlap_tokens=window.chunk_overlap_token_size,
                    source_content=doc.text,
                )
            documents[key] = report = _measure(doc, chunks)
            hits.update(
                (key, label)
                for label, match in report["evidence"].items()
                if match["chunk_index"] is not None
            )
        if baseline is None:
            baseline = hits
        results[name] = {
            "intact": len(hits),
            "coverage": len(hits) / total,
            "gained": sorted(hits - baseline),
            "lost": sorted(baseline - hits),
            **{
                metric: sum(d[metric] for d in documents.values())
                for metric in ("chunks", "tokens", "repeated_chars")
            },
            "documents": documents,
        }
    return {"baseline": experiment.baseline, "passages": total, "profiles": results}


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment", type=Path, help="JSON profiles and labeled documents"
    )
    parser.add_argument("--model", default="gpt-4o-mini", help="tiktoken model name")
    parser.add_argument(
        "--fail-on-loss",
        action="store_true",
        help="exit 1 if any profile loses a baseline passage",
    )
    args = parser.parse_args(argv)
    try:
        experiment = Experiment.model_validate(
            json.loads(args.experiment.read_bytes(), object_pairs_hook=_unique_keys)
        )
        report = compare(experiment, TiktokenTokenizer(args.model))
    except ChunkTokenLimitExceededError as exc:
        parser.error(f"chunk exceeds {exc.chunk_token_limit} tokens")
    except (ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(
        args.fail_on_loss and any(p["lost"] for p in report["profiles"].values())
    )


if __name__ == "__main__":
    raise SystemExit(main())

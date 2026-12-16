"""Reuse stored vectors during an offline vector storage rebuild.

``lightrag-rebuild-vdb`` drops a vector storage and re-embeds every record from
its authoritative source. When the embedding model has not changed, most of
those vectors already exist: in the storage being rebuilt (a consistency
repair) or in the vector backend the workspace is moving away from (a backend
switch). ``StoredVectorReuse`` copies them instead of paying the embedding
provider again.

Rules a caller must follow (the mechanism is in
``docs/design/RebuildVectorReuse.md``):

- The source must hold vectors of the embedding space the target is rebuilt
  in. Open it with the same embedding function as the target, so a source of
  another model or dimension refuses to attach
  (``VectorSpaceMismatchError``) instead of being copied.
- A vector is reused only when the source's stored ``content`` for that id
  equals, character for character, the content the rebuild is about to embed.
  Anything else (no stored row, no stored content, edited content, a vector of
  the wrong length or with a non-finite value) is embedded as usual.
- Read the source before the target is dropped: ``collect`` runs while the
  rebuild prepares its spool, which is always before the drop, so the target
  itself may serve as its own source.
"""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any, Dict

import numpy as np

from lightrag.exceptions import StorageCapabilityError
from lightrag.utils import EmbeddingFunc, logger


class StoredVectorReuse:
    """Serve stored vectors to a target's embedding calls, by exact content.

    One instance serves one target (one ``stats`` dict). ``collect`` reads
    the source for a prepared batch, ``offer`` makes the result available to
    ``wrap``-ped embedding calls, and ``release`` forgets it once the target
    has flushed what was offered.
    """

    def __init__(self, source, *, label: str = ""):
        self.source = source
        self.label = label
        self._vectors: Dict[str, np.ndarray] = {}
        self.stats: Dict[str, int] = {
            # Prepared records whose stored vector matched and was kept.
            "reusable": 0,
            # Prepared records the source had no usable vector for.
            "unmatched": 0,
            # Of those, records whose stored content differs from the source.
            "stale": 0,
            # Texts served from stored vectors / sent to the provider.
            "vectors_reused": 0,
            "vectors_embedded": 0,
        }

    async def collect(
        self, payload: Dict[str, Dict[str, Any]], embedding_dim: int
    ) -> Dict[str, np.ndarray]:
        """Return ``{content: vector}`` for every payload id the source can
        serve. Source read errors propagate: the caller runs before the drop,
        so a failed read destroys nothing."""
        ids = [vdb_id for vdb_id, record in payload.items() if record.get("content")]
        rows = await self._read_rows(ids) if ids else {}
        vectors = await self.source.get_vectors_by_ids(ids) if ids else {}
        reusable: Dict[str, np.ndarray] = {}
        for vdb_id in ids:
            content = payload[vdb_id]["content"]
            row = rows.get(vdb_id)
            stored = row.get("content") if isinstance(row, dict) else None
            if stored is not None and stored != content:
                self.stats["stale"] += 1
                continue
            vector = _valid_vector(vectors.get(vdb_id), embedding_dim)
            if stored is None or vector is None:
                continue
            reusable[content] = vector
        matched = sum(
            1 for record in payload.values() if record.get("content") in reusable
        )
        self.stats["reusable"] += matched
        self.stats["unmatched"] += len(payload) - matched
        return reusable

    async def _read_rows(self, ids: list[str]) -> Dict[str, Any]:
        """Stored rows by id. The strict read raises on a failed read rather
        than reporting a miss; a backend without it falls back to
        ``get_by_ids``, whose misses only cost a re-embedding."""
        try:
            rows = await self.source.get_by_ids_strict(ids)
            return dict(zip(ids, rows))
        except StorageCapabilityError:
            rows = await self.source.get_by_ids(ids)
            return {
                str(row.get("id")): row
                for row in rows or []
                if isinstance(row, dict) and row.get("id") is not None
            }

    def offer(self, reusable: Dict[str, np.ndarray]) -> None:
        self._vectors.update(reusable)

    def release(self) -> None:
        self._vectors.clear()

    def wrap(self, embedding_func: EmbeddingFunc) -> EmbeddingFunc:
        """A copy of ``embedding_func`` that answers offered texts from stored
        vectors and sends only the rest to the provider.

        The copy keeps every declared attribute (model, dimension, limits), so
        the target's provenance checks and the wrapper's shape validation see
        the same function. Query-context calls are never served: only document
        vectors are stored.
        """
        inner = embedding_func.func

        @functools.wraps(inner)
        async def serve(texts, *args, **kwargs):
            if kwargs.get("context") == "query" or not self._vectors:
                self.stats["vectors_embedded"] += len(texts)
                return await inner(texts, *args, **kwargs)
            found = [self._vectors.get(text) for text in texts]
            missing = [text for text, vector in zip(texts, found) if vector is None]
            self.stats["vectors_reused"] += len(texts) - len(missing)
            self.stats["vectors_embedded"] += len(missing)
            if not missing:
                return np.stack(found)
            embedded = iter(np.asarray(await inner(missing, *args, **kwargs)))
            return np.stack(
                [vector if vector is not None else next(embedded) for vector in found]
            )

        return replace(embedding_func, func=serve)

    def log_summary(self) -> None:
        logger.info(
            f"Rebuild {self.label}: {self.stats['vectors_reused']} stored "
            f"vector(s) reused, {self.stats['vectors_embedded']} embedded "
            f"({self.stats['stale']} stale, "
            f"{self.stats['unmatched'] - self.stats['stale']} without a stored vector)"
        )


def _valid_vector(value: Any, embedding_dim: int) -> np.ndarray | None:
    if value is None:
        return None
    try:
        vector = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if vector.shape != (embedding_dim,) or not np.isfinite(vector).all():
        return None
    return vector

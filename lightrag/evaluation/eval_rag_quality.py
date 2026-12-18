#!/usr/bin/env python3
"""
RAGAS Evaluation Script for LightRAG System

Evaluates RAG response quality using RAGAS metrics:
- Faithfulness: Is the answer factually accurate based on context?
- Answer Relevance: Is the answer relevant to the question?
- Context Recall: Is all relevant information retrieved?
- Context Precision: Is retrieved context clean without noise?

Usage:
    # Use defaults (sample_dataset.json, http://localhost:9621)
    python lightrag/evaluation/eval_rag_quality.py

    # Specify custom dataset
    python lightrag/evaluation/eval_rag_quality.py --dataset my_test.json
    python lightrag/evaluation/eval_rag_quality.py -d my_test.json

    # Specify custom RAG endpoint
    python lightrag/evaluation/eval_rag_quality.py --ragendpoint http://my-server.com:9621
    python lightrag/evaluation/eval_rag_quality.py -r http://my-server.com:9621

    # Specify both
    python lightrag/evaluation/eval_rag_quality.py -d my_test.json -r http://localhost:9621

    # Record each finished case; rerun the same command to resume after a crash
    python lightrag/evaluation/eval_rag_quality.py -d my_test.json --checkpoint run.jsonl

    # Get help
    python lightrag/evaluation/eval_rag_quality.py --help

Results are saved to: lightrag/evaluation/results/
    - results_YYYYMMDD_HHMMSS_<8 hex>.csv   (CSV export for analysis)
    - results_YYYYMMDD_HHMMSS_<8 hex>.json  (Full results with details)
    Both files of one run share the same name; the suffix keeps runs apart.

Technical Notes:
    - Uses stable RAGAS API (LangchainLLMWrapper) for maximum compatibility
    - Supports custom OpenAI-compatible endpoints via EVAL_LLM_BINDING_HOST
    - Enables bypass_n mode for endpoints that don't support 'n' parameter
    - Deprecation warnings are suppressed for cleaner output
"""

import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import sys
import time
import uuid
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import httpx
from dotenv import load_dotenv
from lightrag.utils import get_env_value, logger

# Suppress LangchainLLMWrapper deprecation warning
# We use LangchainLLMWrapper for stability and compatibility with all RAGAS versions
warnings.filterwarnings(
    "ignore",
    message=".*LangchainLLMWrapper is deprecated.*",
    category=DeprecationWarning,
)

# Suppress token usage warning for custom OpenAI-compatible endpoints
# Custom endpoints (vLLM, SGLang, etc.) often don't return usage information
# This is non-critical as token tracking is not required for RAGAS evaluation
warnings.filterwarnings(
    "ignore",
    message=".*Unexpected type for token usage.*",
    category=UserWarning,
)

# Default RAGAS judge model on OpenAI's API. RAGAS sets the judge's temperature
# to 0.01, which gpt-6-luna accepts only with reasoning disabled, so the default
# model is sent with reasoning_effort="none" unless EVAL_LLM_REASONING_EFFORT
# names another effort.
DEFAULT_EVAL_LLM_MODEL = "gpt-6-luna"
DEFAULT_EVAL_LLM_REASONING_EFFORT = "none"

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# use the .env that is inside the current folder
# allows to use different .env file for each lightrag instance
# the OS environment variables take precedence over the .env file
load_dotenv(dotenv_path=".env", override=False)

# Conditional imports. An ImportError here means "not installed" OR "installed
# but broken" (e.g. a ragas/langchain version mismatch); keep the exception so
# RAGEvaluator can report the real cause instead of a generic install hint.
_RAGAS_IMPORT_ERROR: ImportError | None = None
try:
    from datasets import Dataset
    from ragas import aevaluate

    # ragas 0.4 deprecates these top-level exports in favour of
    # ragas.metrics.collections, but the collections metrics are not accepted
    # by ragas.aevaluate() and reject LangchainLLMWrapper, so they are not a
    # drop-in replacement. Silence only this import's notice, scoped locally.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Importing \w+ from 'ragas\.metrics' is deprecated",
            category=DeprecationWarning,
        )
        from ragas.metrics import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )
    from ragas.llms import LangchainLLMWrapper
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from tqdm.auto import tqdm

    RAGAS_AVAILABLE = True

except ImportError as exc:
    RAGAS_AVAILABLE = False
    _RAGAS_IMPORT_ERROR = exc
    Dataset = None
    aevaluate = None
    LangchainLLMWrapper = None


CONNECT_TIMEOUT_SECONDS = 180.0
READ_TIMEOUT_SECONDS = 300.0
TOTAL_TIMEOUT_SECONDS = 180.0


def _is_nan(value: Any) -> bool:
    """Return True when value is a float NaN."""
    return isinstance(value, float) and math.isnan(value)


def _nan_to_null(value: Any) -> Any:
    """Return a copy of value with every float NaN replaced by None.

    json.dump writes a NaN as the bare token ``NaN``, which is not JSON:
    strict parsers such as JavaScript's ``JSON.parse`` reject the whole file.
    """
    if _is_nan(value):
        return None
    if isinstance(value, dict):
        return {key: _nan_to_null(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_nan_to_null(item) for item in value]
    return value


def _normalize_source_key(value: Any) -> str:
    """Normalize separators without changing the API's case-sensitive key."""
    return value.replace("\\", "/") if isinstance(value, str) else ""


#: Version of the checkpoint file layout; a file written with another
#: version is refused instead of guessed at.
CHECKPOINT_FORMAT_VERSION = 1


class EvalCheckpoint:
    """Append-only JSONL record of finished test cases, for resuming a run.

    The first line is a header holding a fingerprint of everything that
    decides a case's score (the dataset, the LightRAG endpoint and query
    settings, the judge and embedding models). Every later line is one
    finished case, written and flushed as soon as the case completes, so an
    interrupted run loses at most the cases still in flight.

    Rules for callers:

    - Call ``load()`` before any evaluation request. It raises ``ValueError``
      when the file belongs to another fingerprint or is damaged anywhere but
      its last line; nothing in it is reused then.
    - Only scored cases are reused. A case recorded with an ``error`` runs
      again, and its new record supersedes the old one.
    - A torn final line (the process died mid-write) is dropped and cut off
      the file, so the next append starts on a clean line.

    Format and reasoning: docs/EvaluationCheckpoint.md.
    """

    def __init__(self, path: str | Path, fingerprint: str):
        self.path = Path(path)
        self.fingerprint = fingerprint
        self._handle = None

    @staticmethod
    def case_key(idx: int, test_case: Dict[str, Any]) -> str:
        """Stable key of a case: its ``case_id`` when the dataset has them."""
        case_id = test_case.get("case_id")
        return f"case:{case_id}" if case_id is not None else f"test:{idx}"

    def load(self) -> Dict[str, Dict[str, Any]]:
        """Return the scored results recorded so far, keyed by ``case_key``."""
        if not self.path.exists() or self.path.stat().st_size == 0:
            return {}

        raw = self.path.read_bytes()
        lines = raw.split(b"\n")
        # A file that does not end in a newline was cut off mid-write; only
        # that last fragment may be unreadable.
        torn_tail = lines.pop()

        def parse(line: bytes, number: int) -> Dict[str, Any]:
            try:
                record = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise ValueError(
                    f"Checkpoint {self.path} is damaged at line {number}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"Checkpoint {self.path} is damaged at line {number}: "
                    "expected a JSON object"
                )
            return record

        if not lines:
            # Only a torn header was written: nothing finished yet.
            self._truncate_to(0)
            return {}

        header = parse(lines[0], 1)
        if (
            header.get("type") != "header"
            or header.get("version") != CHECKPOINT_FORMAT_VERSION
        ):
            raise ValueError(
                f"{self.path} is not a version {CHECKPOINT_FORMAT_VERSION} "
                "evaluation checkpoint"
            )
        if header.get("fingerprint") != self.fingerprint:
            raise ValueError(
                f"Checkpoint {self.path} was written for a different dataset "
                "or different evaluation settings (LightRAG endpoint, query "
                "top_k, judge or embedding model). Delete it, or pass another "
                "--checkpoint path, to start a fresh run."
            )

        results: Dict[str, Dict[str, Any]] = {}
        for number, line in enumerate(lines[1:], 2):
            if not line.strip():
                continue
            record = parse(line, number)
            key = record.get("key")
            result = record.get("result")
            if (
                record.get("type") != "result"
                or not isinstance(key, str)
                or not isinstance(result, dict)
            ):
                raise ValueError(
                    f"Checkpoint {self.path} is damaged at line {number}: "
                    "not a result record"
                )
            if result.get("error") or not result.get("metrics"):
                # The last record of a case wins: a failed one runs again.
                results.pop(key, None)
            else:
                results[key] = result

        if torn_tail:
            logger.warning(
                "Checkpoint %s ends with an incomplete record (the previous "
                "run stopped mid-write); that case will run again",
                self.path,
            )
            self._truncate_to(len(raw) - len(torn_tail))
        return results

    def _truncate_to(self, size: int) -> None:
        with open(self.path, "r+b") as f:
            f.truncate(size)

    def open(self) -> None:
        """Open for appending, writing the header if the file is new."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self.path.exists() or self.path.stat().st_size == 0
        self._handle = open(self.path, "a", encoding="utf-8")
        if is_new:
            self._write(
                {
                    "type": "header",
                    "version": CHECKPOINT_FORMAT_VERSION,
                    "fingerprint": self.fingerprint,
                    "created_at": datetime.now().isoformat(),
                }
            )

    def append(self, key: str, result: Dict[str, Any]) -> None:
        """Record one finished case durably before returning."""
        self._write({"type": "result", "key": key, "result": result})

    def _write(self, record: Dict[str, Any]) -> None:
        if self._handle is None:
            raise RuntimeError("EvalCheckpoint.open() must be called first")
        # NaN stays the bare token here: the checkpoint is read back only by
        # json.loads, which restores it, so an unscored metric is not turned
        # into a null that the statistics would not recognise.
        self._handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


#: Metric names averaged in benchmark stats, shared so the all-failed and
#: has-successes branches of _calculate_benchmark_stats agree on the keys.
_METRIC_NAMES = (
    "faithfulness",
    "answer_relevance",
    "context_recall",
    "context_precision",
    "ragas_score",
)


class RAGEvaluator:
    """Evaluate RAG system quality using RAGAS metrics"""

    # Class default so the warning fires once per evaluator instance.
    _warned_missing_chunk_indices = False

    # Class default so evaluators built without __init__ run unchanged.
    checkpoint_path: Path | None = None

    def __init__(
        self,
        test_dataset_path: str = None,
        rag_api_url: str = None,
        checkpoint_path: str | None = None,
    ):
        """
        Initialize evaluator with test dataset

        Args:
            test_dataset_path: Path to test dataset JSON file
            rag_api_url: Base URL of LightRAG API (e.g., http://localhost:9621)
                        If None, will try to read from environment or use default
            checkpoint_path: Optional JSONL file recording each finished case.
                        If it already holds cases of the same run settings,
                        those scored cases are reused instead of re-evaluated
                        (see ``EvalCheckpoint``).

        Environment Variables:
            EVAL_LLM_MODEL: LLM model for evaluation (default: gpt-6-luna)
            EVAL_LLM_REASONING_EFFORT: reasoning_effort sent to the evaluation LLM
                (default: "none" for gpt-6-luna, not sent for other models)
            EVAL_EMBEDDING_MODEL: Embedding model for evaluation (default: text-embedding-3-large)
            EVAL_LLM_BINDING_API_KEY: API key for LLM (fallback to OPENAI_API_KEY)
            EVAL_LLM_BINDING_HOST: Custom endpoint URL for LLM (optional)
            EVAL_EMBEDDING_BINDING_API_KEY: API key for embeddings (fallback: EVAL_LLM_BINDING_API_KEY -> OPENAI_API_KEY)
            EVAL_EMBEDDING_BINDING_HOST: Custom endpoint URL for embeddings (fallback: EVAL_LLM_BINDING_HOST)

        Raises:
            ImportError: If the RAGAS stack (ragas, datasets, langchain-openai)
                is not installed or fails to import; the message carries the
                original import error
            EnvironmentError: If EVAL_LLM_BINDING_API_KEY and OPENAI_API_KEY are both not set
        """
        # Validate RAGAS dependencies are installed
        if not RAGAS_AVAILABLE:
            raise ImportError(
                f"RAGAS dependencies are unavailable ({_RAGAS_IMPORT_ERROR}). "
                "If they are not installed, install them with: "
                'pip install "lightrag-hku[evaluation]"'
            ) from _RAGAS_IMPORT_ERROR

        if test_dataset_path is None:
            test_dataset_path = Path(__file__).parent / "sample_dataset.json"
        self.test_dataset_path = Path(test_dataset_path)
        self.test_cases = self._load_test_dataset()

        # Configure evaluation LLM (for RAGAS scoring)
        eval_llm_api_key = os.getenv("EVAL_LLM_BINDING_API_KEY") or os.getenv(
            "OPENAI_API_KEY"
        )
        if not eval_llm_api_key:
            raise EnvironmentError(
                "EVAL_LLM_BINDING_API_KEY or OPENAI_API_KEY is required for evaluation. "
                "Set EVAL_LLM_BINDING_API_KEY to use a custom API key, "
                "or ensure OPENAI_API_KEY is set."
            )

        eval_model = os.getenv("EVAL_LLM_MODEL") or DEFAULT_EVAL_LLM_MODEL
        eval_reasoning_effort = os.getenv("EVAL_LLM_REASONING_EFFORT") or (
            DEFAULT_EVAL_LLM_REASONING_EFFORT
            if eval_model == DEFAULT_EVAL_LLM_MODEL
            else None
        )
        eval_llm_base_url = os.getenv("EVAL_LLM_BINDING_HOST")

        # Configure evaluation embeddings (for RAGAS scoring)
        # Fallback chain: EVAL_EMBEDDING_BINDING_API_KEY -> EVAL_LLM_BINDING_API_KEY -> OPENAI_API_KEY
        eval_embedding_api_key = (
            os.getenv("EVAL_EMBEDDING_BINDING_API_KEY")
            or os.getenv("EVAL_LLM_BINDING_API_KEY")
            or os.getenv("OPENAI_API_KEY")
        )
        eval_embedding_model = os.getenv(
            "EVAL_EMBEDDING_MODEL", "text-embedding-3-large"
        )
        # Fallback chain: EVAL_EMBEDDING_BINDING_HOST -> EVAL_LLM_BINDING_HOST -> None
        eval_embedding_base_url = os.getenv("EVAL_EMBEDDING_BINDING_HOST") or os.getenv(
            "EVAL_LLM_BINDING_HOST"
        )

        # Create LLM and Embeddings instances for RAGAS
        llm_kwargs = {
            "model": eval_model,
            "api_key": eval_llm_api_key,
            "max_retries": get_env_value("EVAL_LLM_MAX_RETRIES", 5, int),
            "request_timeout": get_env_value("EVAL_LLM_TIMEOUT", 180, int),
        }
        embedding_kwargs = {
            "model": eval_embedding_model,
            "api_key": eval_embedding_api_key,
        }

        if eval_reasoning_effort:
            llm_kwargs["reasoning_effort"] = eval_reasoning_effort

        if eval_llm_base_url:
            llm_kwargs["base_url"] = eval_llm_base_url

        if eval_embedding_base_url:
            embedding_kwargs["base_url"] = eval_embedding_base_url

        # Create base LangChain LLM
        base_llm = ChatOpenAI(**llm_kwargs)
        self.eval_embeddings = OpenAIEmbeddings(**embedding_kwargs)

        # Wrap LLM with LangchainLLMWrapper and enable bypass_n mode for custom endpoints
        # This ensures compatibility with endpoints that don't support the 'n' parameter
        # by generating multiple outputs through repeated prompts instead of using 'n' parameter
        try:
            self.eval_llm = LangchainLLMWrapper(
                langchain_llm=base_llm,
                bypass_n=True,  # Enable bypass_n to avoid passing 'n' to OpenAI API
            )
            logger.debug("Successfully configured bypass_n mode for LLM wrapper")
        except Exception as e:
            logger.warning(
                "Could not configure LangchainLLMWrapper with bypass_n: %s. "
                "Using base LLM directly, which may cause warnings with custom endpoints.",
                e,
            )
            self.eval_llm = base_llm

        if rag_api_url is None:
            rag_api_url = os.getenv("LIGHTRAG_API_URL", "http://localhost:9621")

        self.rag_api_url = rag_api_url.rstrip("/")
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.results_dir = Path(__file__).parent / "results"
        self.results_dir.mkdir(exist_ok=True)

        # Store configuration values for display
        self.eval_model = eval_model
        self.eval_reasoning_effort = eval_reasoning_effort
        self.eval_embedding_model = eval_embedding_model
        self.eval_llm_base_url = eval_llm_base_url
        self.eval_embedding_base_url = eval_embedding_base_url
        self.eval_max_retries = llm_kwargs["max_retries"]
        self.eval_timeout = llm_kwargs["request_timeout"]

        # Display configuration
        self._display_configuration()

    def _display_configuration(self):
        """Display all evaluation configuration settings"""
        logger.info("Evaluation Models:")
        logger.info("  • LLM Model:            %s", self.eval_model)
        if self.eval_reasoning_effort:
            logger.info("  • Reasoning Effort:     %s", self.eval_reasoning_effort)
        logger.info("  • Embedding Model:      %s", self.eval_embedding_model)

        # Display LLM endpoint
        if self.eval_llm_base_url:
            logger.info("  • LLM Endpoint:         %s", self.eval_llm_base_url)
            logger.info(
                "  • Bypass N-Parameter:   Enabled (use LangchainLLMWrapper for compatibility)"
            )
        else:
            logger.info("  • LLM Endpoint:         OpenAI Official API")

        # Display Embedding endpoint (only if different from LLM)
        if self.eval_embedding_base_url:
            if self.eval_embedding_base_url != self.eval_llm_base_url:
                logger.info(
                    "  • Embedding Endpoint:   %s", self.eval_embedding_base_url
                )
            # If same as LLM endpoint, no need to display separately
        elif not self.eval_llm_base_url:
            # Both using OpenAI - already displayed above
            pass
        else:
            # LLM uses custom endpoint, but embeddings use OpenAI
            logger.info("  • Embedding Endpoint:   OpenAI Official API")

        logger.info("Concurrency & Rate Limiting:")
        query_top_k = get_env_value("EVAL_QUERY_TOP_K", 10, int)
        logger.info("  • Query Top-K:          %s Entities/Relations", query_top_k)
        logger.info("  • LLM Max Retries:      %s", self.eval_max_retries)
        logger.info("  • LLM Timeout:          %s seconds", self.eval_timeout)

        logger.info("Test Configuration:")
        logger.info("  • Total Test Cases:     %s", len(self.test_cases))
        logger.info("  • Test Dataset:         %s", self.test_dataset_path.name)
        logger.info("  • LightRAG API:         %s", self.rag_api_url)
        logger.info("  • Results Directory:    %s", self.results_dir.name)

    def _load_test_dataset(self) -> List[Dict[str, Any]]:
        """Load test cases, validating them before any evaluation request.

        Rejects a case without a usable ``question`` or ``ground_truth``, case
        IDs that would make comparison ambiguous, and malformed source judgments.
        """
        if not self.test_dataset_path.exists():
            raise FileNotFoundError(f"Test dataset not found: {self.test_dataset_path}")

        with open(self.test_dataset_path, encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            raise ValueError(
                f"{self.test_dataset_path}: expected a JSON object at the root"
            )

        test_cases = data.get("test_cases")
        if not isinstance(test_cases, list) or not test_cases:
            # An empty or missing (e.g. misspelled) "test_cases" list is a
            # misconfigured dataset: fail here rather than report a run with
            # zero tests as a completed evaluation.
            raise ValueError(
                f"Test dataset {self.test_dataset_path} has no test cases: "
                'expected a non-empty "test_cases" list'
            )
        case_ids: set[str] = set()
        first_case_without_id = None
        for index, test_case in enumerate(test_cases, 1):
            if not isinstance(test_case, dict):
                raise ValueError(
                    f"{self.test_dataset_path}: test case {index} is not an object"
                )
            for field in ("question", "ground_truth"):
                value = test_case.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"{self.test_dataset_path}: test case {index} must provide "
                        f"a non-blank string for {field!r}"
                    )
            if "expected_sources" in test_case:
                sources = test_case["expected_sources"]
                if not isinstance(sources, list) or any(
                    not isinstance(source, str) or not source.strip()
                    for source in sources
                ):
                    raise ValueError(
                        f"{self.test_dataset_path}: test case {index} expected_sources "
                        "must be a list of non-empty strings"
                    )
            if not isinstance(
                test_case.get("source_judgments_exhaustive", False), bool
            ):
                raise ValueError(
                    f"{self.test_dataset_path}: test case {index} "
                    "source_judgments_exhaustive must be true or false"
                )
            case_id = test_case.get("case_id")
            if case_id is None:
                if first_case_without_id is None:
                    first_case_without_id = index
                continue
            if not isinstance(case_id, str) or not case_id.strip():
                raise ValueError(
                    f"{self.test_dataset_path}: test case {index} has an empty or non-string case_id"
                )
            if case_id in case_ids:
                raise ValueError(
                    f"{self.test_dataset_path}: test case {index} has duplicate case_id {case_id!r}"
                )
            case_ids.add(case_id)
        if case_ids and first_case_without_id is not None:
            raise ValueError(
                f"{self.test_dataset_path}: mixes case_id and non-case_id test cases "
                f"(test case {first_case_without_id} has no case_id)"
            )

        return test_cases

    async def generate_rag_response(
        self,
        question: str,
        client: httpx.AsyncClient,
    ) -> Dict[str, Any]:
        """
        Generate RAG response by calling LightRAG API.

        Args:
            question: The user query.
            client: Shared httpx AsyncClient for connection pooling.

        Returns:
            The answer, contexts in prompt order when available, and chunks by reference.

        Raises:
            Exception: If LightRAG API is unavailable.
        """
        try:
            payload = {
                "query": question,
                "mode": "mix",
                "include_references": True,
                "include_chunk_content": True,  # NEW: Request chunk content in references
                "response_type": "Multiple Paragraphs",
                "top_k": get_env_value("EVAL_QUERY_TOP_K", 10, int),
            }

            # Get API key from environment for authentication
            api_key = os.getenv("LIGHTRAG_API_KEY")

            # Prepare headers with optional authentication
            headers = {}
            if api_key:
                headers["X-API-Key"] = api_key

            # Single optimized API call - gets both answer AND chunk content
            response = await client.post(
                f"{self.rag_api_url}/query",
                json=payload,
                headers=headers if headers else None,
            )
            response.raise_for_status()
            result = response.json()

            answer = result.get("response", "No response generated")
            references = result.get("references", [])

            # DEBUG: Inspect the API response
            logger.debug("🔍 References Count: %s", len(references))
            if references:
                first_ref = references[0]
                logger.debug("🔍 First Reference Keys: %s", list(first_ref.keys()))
                if "content" in first_ref:
                    content_preview = first_ref["content"]
                    if isinstance(content_preview, list) and content_preview:
                        logger.debug(
                            "🔍 Content Preview (first chunk): %s...",
                            content_preview[0][:100],
                        )
                    elif isinstance(content_preview, str):
                        logger.debug("🔍 Content Preview: %s...", content_preview[:100])

            # Source coverage needs file groups, but Context Precision needs
            # the order in which chunks appeared in the answering prompt.
            has_indices = any(
                ref.get("chunk_indices") is not None for ref in references
            )
            ranked_chunks = {}
            reference_groups = []
            for ref in references:
                content = ref.get("content", [])
                if isinstance(content, list):
                    chunks = list(content)
                elif isinstance(content, str):
                    # Backward compatibility: if content is still a string
                    # (shouldn't happen), treat it as one chunk.
                    chunks = [content]
                else:
                    chunks = []
                if has_indices:
                    indices = ref.get("chunk_indices")
                    if indices is None and not chunks:
                        indices = []
                    if not isinstance(indices, list) or len(indices) != len(chunks):
                        raise ValueError("chunk_indices must match the content length")
                    for i, chunk in zip(indices, chunks):
                        if type(i) is not int or i < 0 or i in ranked_chunks:
                            raise ValueError(
                                "chunk_indices must be unique non-negative integers"
                            )
                        ranked_chunks[i] = chunk
                reference_groups.append(
                    {
                        "reference_id": ref.get("reference_id"),
                        "file_path": ref.get("file_path"),
                        "content": chunks,
                    }
                )

            if has_indices:
                contexts = [ranked_chunks[i] for i in sorted(ranked_chunks)]
            else:
                # An older server omits positions on every answer: say it once.
                if len(reference_groups) > 1 and not self._warned_missing_chunk_indices:
                    self._warned_missing_chunk_indices = True
                    logger.warning(
                        "Missing chunk_indices from /query. Using file order for "
                        "RAGAS, which may affect Context Precision."
                    )
                contexts = [
                    chunk for ref in reference_groups for chunk in ref["content"]
                ]

            return {
                "answer": answer,
                "contexts": contexts,  # List of strings from actual retrieved chunks
                "references": reference_groups,
            }

        except httpx.ConnectError as e:
            raise Exception(
                f"❌ Cannot connect to LightRAG API at {self.rag_api_url}\n"
                f"   Make sure LightRAG server is running:\n"
                f"   python -m lightrag.api.lightrag_server\n"
                f"   Error: {str(e)}"
            )
        except httpx.HTTPStatusError as e:
            raise Exception(
                f"LightRAG API error {e.response.status_code}: {e.response.text}"
            )
        except httpx.ReadTimeout as e:
            raise Exception(
                f"Request timeout after waiting for response\n"
                f"   Question: {question[:100]}...\n"
                f"   Error: {str(e)}"
            )
        except Exception as e:
            raise Exception(f"Error calling LightRAG API: {type(e).__name__}: {str(e)}")

    def _calculate_source_coverage(
        self,
        test_case: Dict[str, Any],
        references: List[Dict[str, Any]],
    ) -> Dict[str, Any] | None:
        """Compare retrieved reference documents with explicit judgments.

        Missing judgments produce no block. An empty judgment requires no documents.
        Precision is measured only for declared exhaustive judgments.
        """
        if "expected_sources" not in test_case:
            return None

        expected_sources = list(
            dict.fromkeys(
                _normalize_source_key(key) for key in test_case["expected_sources"]
            )
        )
        retrieved_sources = list(
            dict.fromkeys(
                key
                for reference in references
                if (key := _normalize_source_key(reference.get("file_path")))
            )
        )
        matched_count = len(set(expected_sources).intersection(retrieved_sources))
        coverage: Dict[str, Any] = {
            "expected_sources": expected_sources,
            "retrieved_sources": retrieved_sources,
            # Recall is undefined without required documents, but "all
            # required documents were hit" is vacuously true.
            "document_recall": (
                matched_count / len(expected_sources) if expected_sources else None
            ),
            "all_required_documents_hit": matched_count == len(expected_sources),
        }

        if test_case.get("source_judgments_exhaustive", False):
            coverage["document_precision"] = (
                matched_count / len(retrieved_sources) if retrieved_sources else None
            )

        return coverage

    def _calculate_source_coverage_stats(
        self, results: List[Dict[str, Any]]
    ) -> Dict[str, Any] | None:
        """Aggregate per-case coverage, or None when no case has judgments."""
        coverages = [
            result["source_coverage"]
            for result in results
            if result.get("source_coverage") is not None
        ]
        if not coverages:
            return None

        recalls = [
            coverage["document_recall"]
            for coverage in coverages
            if coverage["document_recall"] is not None
        ]
        precisions = [
            coverage["document_precision"]
            for coverage in coverages
            if coverage.get("document_precision") is not None
        ]
        stats: Dict[str, Any] = {
            "judged_tests": len(coverages),
            "average_document_recall": (
                round(sum(recalls) / len(recalls), 4) if recalls else None
            ),
            "all_required_documents_hit_rate": round(
                sum(
                    1
                    for coverage in coverages
                    if coverage["all_required_documents_hit"]
                )
                / len(coverages),
                4,
            ),
        }
        if precisions:
            stats["average_document_precision"] = round(
                sum(precisions) / len(precisions), 4
            )
        return stats

    async def evaluate_single_case(
        self,
        idx: int,
        test_case: Dict[str, Any],
        rag_semaphore: asyncio.Semaphore,
        eval_semaphore: asyncio.Semaphore,
        client: httpx.AsyncClient,
        progress_counter: Dict[str, int],
        position_pool: asyncio.Queue,
        pbar_creation_lock: asyncio.Lock,
    ) -> Dict[str, Any]:
        """
        Evaluate a single test case with two-stage pipeline concurrency control

        Args:
            idx: Test case index (1-based)
            test_case: Test case dictionary with question and ground_truth
            rag_semaphore: Semaphore to control overall concurrency (covers entire function)
            eval_semaphore: Semaphore to control RAGAS evaluation concurrency (Stage 2)
            client: Shared httpx AsyncClient for connection pooling
            progress_counter: Shared dictionary for progress tracking
            position_pool: Queue of available tqdm position indices
            pbar_creation_lock: Lock to serialize tqdm creation and prevent race conditions

        Returns:
            Evaluation result dictionary
        """
        # rag_semaphore controls the entire evaluation process to prevent
        # all RAG responses from being generated at once when eval is slow
        async with rag_semaphore:
            question = test_case["question"]
            ground_truth = test_case["ground_truth"]
            case_id = test_case.get("case_id")

            # Stage 1: Generate RAG response
            try:
                rag_response = await self.generate_rag_response(
                    question=question, client=client
                )
            except Exception as e:
                logger.error("Error generating response for test %s: %s", idx, str(e))
                progress_counter["completed"] += 1
                result = {
                    "test_number": idx,
                    "question": question,
                    "error": str(e),
                    "metrics": {},
                    "ragas_score": 0,
                    "timestamp": datetime.now().isoformat(),
                }
                if case_id is not None:
                    result["case_id"] = case_id
                return result

            # *** CRITICAL FIX: Use actual retrieved contexts, NOT ground_truth ***
            retrieved_contexts = rag_response["contexts"]
            source_coverage = self._calculate_source_coverage(
                test_case, rag_response.get("references", [])
            )

            # Prepare dataset for RAGAS evaluation with CORRECT contexts
            eval_dataset = Dataset.from_dict(
                {
                    "question": [question],
                    "answer": [rag_response["answer"]],
                    "contexts": [retrieved_contexts],
                    "ground_truth": [ground_truth],
                }
            )

            # Stage 2: Run RAGAS evaluation (controlled by eval_semaphore)
            # IMPORTANT: Create fresh metric instances for each evaluation to avoid
            # concurrent state conflicts when multiple tasks run in parallel
            async with eval_semaphore:
                pbar = None
                position = None
                try:
                    # Acquire a position from the pool for this tqdm progress bar
                    position = await position_pool.get()

                    # Serialize tqdm creation to prevent race conditions
                    # Multiple tasks creating tqdm simultaneously can cause display conflicts
                    async with pbar_creation_lock:
                        # Create tqdm progress bar with assigned position to avoid overlapping
                        # leave=False ensures the progress bar is cleared after completion,
                        # preventing accumulation of completed bars and allowing position reuse
                        pbar = tqdm(
                            total=4,
                            desc=f"Eval-{idx:02d}",
                            position=position,
                            leave=False,
                        )
                        # Give tqdm time to initialize and claim its screen position
                        await asyncio.sleep(0.05)

                    # aevaluate, never the sync evaluate(): called inside a
                    # running loop, evaluate() patches it with nest_asyncio,
                    # which breaks anyio cancel scopes on Python 3.14 (every
                    # metric comes back NaN, or the run spins without end).
                    eval_results = await aevaluate(
                        dataset=eval_dataset,
                        metrics=[
                            Faithfulness(),
                            AnswerRelevancy(),
                            ContextRecall(),
                            ContextPrecision(),
                        ],
                        llm=self.eval_llm,
                        embeddings=self.eval_embeddings,
                        _pbar=pbar,
                    )

                    # Convert to DataFrame (RAGAS v0.3+ API)
                    df = eval_results.to_pandas()

                    # Extract scores from first row
                    scores_row = df.iloc[0]

                    # Extract scores (RAGAS v0.3+ uses .to_pandas())
                    result = {
                        "test_number": idx,
                        "question": question,
                        "answer": rag_response["answer"][:200] + "..."
                        if len(rag_response["answer"]) > 200
                        else rag_response["answer"],
                        "ground_truth": ground_truth[:200] + "..."
                        if len(ground_truth) > 200
                        else ground_truth,
                        "project": test_case.get("project", "unknown"),
                        "metrics": {
                            "faithfulness": float(scores_row.get("faithfulness", 0)),
                            "answer_relevance": float(
                                scores_row.get("answer_relevancy", 0)
                            ),
                            "context_recall": float(
                                scores_row.get("context_recall", 0)
                            ),
                            "context_precision": float(
                                scores_row.get("context_precision", 0)
                            ),
                        },
                        "timestamp": datetime.now().isoformat(),
                    }
                    if source_coverage is not None:
                        result["source_coverage"] = source_coverage

                    # Calculate RAGAS score (average of all metrics, excluding NaN values)
                    metrics = result["metrics"]
                    valid_metrics = [v for v in metrics.values() if not _is_nan(v)]
                    if not valid_metrics:
                        # Nothing was scored (e.g. the judge LLM's output could
                        # not be parsed for any metric). Report a failed case
                        # rather than a 0.0 "success" that drags the averages
                        # down as if the RAG answer itself were bad.
                        raise ValueError(
                            "All RAGAS metrics returned NaN; no score could be computed"
                        )
                    ragas_score = sum(valid_metrics) / len(valid_metrics)
                    result["ragas_score"] = round(ragas_score, 4)

                    # Update progress counter
                    progress_counter["completed"] += 1

                    if case_id is not None:
                        result["case_id"] = case_id
                    return result

                except Exception as e:
                    logger.error("Error evaluating test %s: %s", idx, str(e))
                    progress_counter["completed"] += 1
                    result = {
                        "test_number": idx,
                        "question": question,
                        "error": str(e),
                        "metrics": {},
                        "ragas_score": 0,
                        "timestamp": datetime.now().isoformat(),
                    }
                    if case_id is not None:
                        result["case_id"] = case_id
                    return result
                finally:
                    # Force close progress bar to ensure completion
                    if pbar is not None:
                        pbar.close()
                    # Release the position back to the pool for reuse
                    if position is not None:
                        await position_pool.put(position)

    async def evaluate_responses(self) -> List[Dict[str, Any]]:
        """
        Evaluate all test cases in parallel with two-stage pipeline and return metrics

        Returns:
            List of evaluation results with metrics
        """
        # Get evaluation concurrency from environment (default to 2 for parallel evaluation)
        max_async = get_env_value("EVAL_MAX_CONCURRENT", 2, int)
        if max_async < 1:
            # The semaphores below are sized from this value: 0 never admits a
            # test case, so the run would hang without an error, and a negative
            # value raises one that does not name the setting. Fail fast.
            raise ValueError(
                "EVAL_MAX_CONCURRENT must be >= 1 (a non-positive limit lets "
                "no test case start, so the evaluation would never finish); "
                f"got {max_async}"
            )

        # Load the checkpoint before any request, so a mismatched or damaged
        # file fails the run instead of mixing scores of different settings.
        checkpoint = None
        reused: Dict[str, Dict[str, Any]] = {}
        if self.checkpoint_path is not None:
            checkpoint = EvalCheckpoint(self.checkpoint_path, self._run_fingerprint())
            reused = checkpoint.load()
        pending = []
        results_by_idx: Dict[int, Dict[str, Any]] = {}
        for idx, test_case in enumerate(self.test_cases, 1):
            previous = reused.get(EvalCheckpoint.case_key(idx, test_case))
            if previous is not None:
                results_by_idx[idx] = {**previous, "test_number": idx}
            else:
                pending.append((idx, test_case))
        self.resumed_tests = len(results_by_idx)

        logger.info("%s", "=" * 70)
        logger.info("🚀 Starting RAGAS Evaluation of LightRAG System")
        logger.info("🔧 RAGAS Evaluation (Stage 2): %s concurrent", max_async)
        if checkpoint is not None:
            logger.info(
                "💾 Checkpoint: %s (%s of %s cases already scored, %s to run)",
                self.checkpoint_path,
                self.resumed_tests,
                len(self.test_cases),
                len(pending),
            )
        logger.info("%s", "=" * 70)

        # Create two-stage pipeline semaphores
        # Stage 1: RAG generation - allow x2 concurrency to keep evaluation fed
        rag_semaphore = asyncio.Semaphore(max_async * 2)
        # Stage 2: RAGAS evaluation - primary bottleneck
        eval_semaphore = asyncio.Semaphore(max_async)

        # Create progress counter (shared across all tasks)
        progress_counter = {"completed": self.resumed_tests}

        # Create position pool for tqdm progress bars
        # Positions range from 0 to max_async-1, ensuring no overlapping displays
        position_pool = asyncio.Queue()
        for i in range(max_async):
            await position_pool.put(i)

        # Create lock to serialize tqdm creation and prevent race conditions
        # This ensures progress bars are created one at a time, avoiding display conflicts
        pbar_creation_lock = asyncio.Lock()

        # Create shared HTTP client with connection pooling and proper timeouts
        # Timeout: 3 minutes for connect, 5 minutes for read (LLM can be slow)
        timeout = httpx.Timeout(
            TOTAL_TIMEOUT_SECONDS,
            connect=CONNECT_TIMEOUT_SECONDS,
            read=READ_TIMEOUT_SECONDS,
        )
        limits = httpx.Limits(
            max_connections=(max_async + 1) * 2,  # Allow buffer for RAG stage
            max_keepalive_connections=max_async + 1,
        )

        async def run_case(idx: int, test_case: Dict[str, Any]) -> None:
            result = await self.evaluate_single_case(
                idx,
                test_case,
                rag_semaphore,
                eval_semaphore,
                client,
                progress_counter,
                position_pool,
                pbar_creation_lock,
            )
            if checkpoint is not None:
                checkpoint.append(EvalCheckpoint.case_key(idx, test_case), result)
            results_by_idx[idx] = result

        if checkpoint is not None:
            checkpoint.open()
        try:
            async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
                # Run all evaluations in parallel (limited by two-stage semaphores)
                await asyncio.gather(
                    *(run_case(idx, test_case) for idx, test_case in pending)
                )
        finally:
            if checkpoint is not None:
                checkpoint.close()

        return [results_by_idx[idx] for idx in sorted(results_by_idx)]

    def _run_fingerprint(self) -> str:
        """Hash of every input that decides a case's score.

        A checkpoint is reused only under the same fingerprint. API keys are
        left out: they change who pays, not what is scored.
        """
        material = {
            "test_cases": self.test_cases,
            "rag_api_url": getattr(self, "rag_api_url", None),
            "query_top_k": get_env_value("EVAL_QUERY_TOP_K", 10, int),
            "eval_model": getattr(self, "eval_model", None),
            "eval_reasoning_effort": getattr(self, "eval_reasoning_effort", None),
            "eval_embedding_model": getattr(self, "eval_embedding_model", None),
            "eval_llm_base_url": getattr(self, "eval_llm_base_url", None),
            "eval_embedding_base_url": getattr(self, "eval_embedding_base_url", None),
        }
        canonical = json.dumps(
            material, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _new_run_id() -> str:
        """Timestamp for readability, UUID suffix so two runs cannot collide."""
        return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

    def _export_to_csv(self, results: List[Dict[str, Any]], run_id: str) -> Path:
        """
        Export evaluation results to CSV file

        Args:
            results: List of evaluation results
            run_id: The run's id from _new_run_id(), shared with the JSON export

        Returns:
            Path to the CSV file

        CSV Format:
            - question: The test question
            - project: Project context
            - faithfulness: Faithfulness score (0-1)
            - answer_relevance: Answer relevance score (0-1)
            - context_recall: Context recall score (0-1)
            - context_precision: Context precision score (0-1)
            - ragas_score: Overall RAGAS score (0-1)
            - timestamp: When evaluation was run
        """
        csv_path = self.results_dir / f"results_{run_id}.csv"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "test_number",
                "question",
                "project",
                "faithfulness",
                "answer_relevance",
                "context_recall",
                "context_precision",
                "ragas_score",
                "status",
                "timestamp",
            ]
            coverage_present = any(
                result.get("source_coverage") is not None for result in results
            )
            if coverage_present:
                fieldnames.extend(
                    [
                        "document_recall",
                        "all_required_documents_hit",
                        "document_precision",
                    ]
                )

            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for idx, result in enumerate(results, 1):
                metrics = result.get("metrics", {})
                row = {
                    "test_number": idx,
                    "question": result.get("question", ""),
                    "project": result.get("project", "unknown"),
                    "faithfulness": f"{metrics.get('faithfulness', 0):.4f}",
                    "answer_relevance": f"{metrics.get('answer_relevance', 0):.4f}",
                    "context_recall": f"{metrics.get('context_recall', 0):.4f}",
                    "context_precision": f"{metrics.get('context_precision', 0):.4f}",
                    "ragas_score": f"{result.get('ragas_score', 0):.4f}",
                    "status": "success" if metrics else "error",
                    "timestamp": result.get("timestamp", ""),
                }
                if coverage_present:
                    coverage = result.get("source_coverage") or {}
                    recall = coverage.get("document_recall")
                    precision = coverage.get("document_precision")
                    row["document_recall"] = (
                        f"{recall:.4f}" if recall is not None else ""
                    )
                    row["all_required_documents_hit"] = (
                        str(bool(coverage["all_required_documents_hit"])).lower()
                        if coverage
                        else ""
                    )
                    row["document_precision"] = (
                        f"{precision:.4f}" if precision is not None else ""
                    )
                writer.writerow(row)

        return csv_path

    def _format_metric(self, value: float, width: int = 6) -> str:
        """
        Format a metric value for display, handling NaN gracefully

        Args:
            value: The metric value to format
            width: The width of the formatted string

        Returns:
            Formatted string (e.g., "0.8523" or "  N/A ")
        """
        if _is_nan(value):
            return "N/A".center(width)
        return f"{value:.4f}".rjust(width)

    def _display_results_table(self, results: List[Dict[str, Any]]):
        """
        Display evaluation results in a formatted table

        Args:
            results: List of evaluation results
        """
        logger.info("")
        logger.info("%s", "=" * 115)
        logger.info("📊 EVALUATION RESULTS SUMMARY")
        logger.info("%s", "=" * 115)

        # Table header
        logger.info(
            "%-4s | %-50s | %6s | %7s | %6s | %7s | %6s | %6s",
            "#",
            "Question",
            "Faith",
            "AnswRel",
            "CtxRec",
            "CtxPrec",
            "RAGAS",
            "Status",
        )
        logger.info("%s", "-" * 115)

        # Table rows
        for result in results:
            test_num = result.get("test_number", 0)
            question = result.get("question", "")
            # Truncate question to 50 chars
            question_display = (
                (question[:47] + "...") if len(question) > 50 else question
            )

            metrics = result.get("metrics", {})
            if metrics:
                # Success case - format each metric, handling NaN values
                faith = metrics.get("faithfulness", 0)
                ans_rel = metrics.get("answer_relevance", 0)
                ctx_rec = metrics.get("context_recall", 0)
                ctx_prec = metrics.get("context_precision", 0)
                ragas = result.get("ragas_score", 0)
                status = "✓"

                logger.info(
                    "%-4d | %-50s | %s | %s | %s | %s | %s | %6s",
                    test_num,
                    question_display,
                    self._format_metric(faith, 6),
                    self._format_metric(ans_rel, 7),
                    self._format_metric(ctx_rec, 6),
                    self._format_metric(ctx_prec, 7),
                    self._format_metric(ragas, 6),
                    status,
                )
            else:
                # Error case
                error = result.get("error", "Unknown error")
                error_display = (error[:20] + "...") if len(error) > 23 else error
                logger.info(
                    "%-4d | %-50s | %6s | %7s | %6s | %7s | %6s | ✗ %s",
                    test_num,
                    question_display,
                    "N/A",
                    "N/A",
                    "N/A",
                    "N/A",
                    "N/A",
                    error_display,
                )

        logger.info("%s", "=" * 115)

        coverage_results = [
            result for result in results if result.get("source_coverage") is not None
        ]
        if coverage_results:
            logger.info("")
            logger.info("%s", "=" * 115)
            logger.info("📄 SOURCE-DOCUMENT COVERAGE")
            logger.info("%s", "=" * 115)
            logger.info(
                "%-4s | %-50s | %6s | %10s", "#", "Question", "Recall", "All Hit"
            )
            logger.info("%s", "-" * 115)
            for result in coverage_results:
                coverage = result["source_coverage"]
                recall = coverage["document_recall"]
                logger.info(
                    "%-4s | %-50s | %6s | %10s",
                    result.get("test_number", 0),
                    (result.get("question", "")[:47] + "...")
                    if len(result.get("question", "")) > 50
                    else result.get("question", ""),
                    "N/A" if recall is None else f"{recall:.4f}",
                    str(bool(coverage["all_required_documents_hit"])).lower(),
                )
            logger.info("%s", "=" * 115)

    def _calculate_benchmark_stats(
        self, results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Calculate benchmark statistics from evaluation results

        Args:
            results: List of evaluation results

        Returns:
            Dictionary with benchmark statistics
        """
        # Filter out results with errors
        valid_results = [r for r in results if r.get("metrics")]
        total_tests = len(results)
        successful_tests = len(valid_results)
        failed_tests = total_tests - successful_tests

        if not valid_results:
            # Every case failed (e.g. an all-NaN RAGAS result, or every RAG
            # call raised). Keep the same keys the success path returns —
            # zeroed rather than omitted — so callers like run() can read
            # average_metrics / min_ragas_score / max_ragas_score
            # unconditionally instead of branching on whether anything
            # succeeded.
            return {
                "total_tests": total_tests,
                "successful_tests": 0,
                "failed_tests": failed_tests,
                "success_rate": 0.0,
                "average_metrics": dict.fromkeys(_METRIC_NAMES, 0.0),
                "min_ragas_score": 0,
                "max_ragas_score": 0,
            }

        # Calculate averages for each metric (handling NaN values correctly)
        # Track both sum and count for each metric to handle NaN values properly
        metrics_data = {name: {"sum": 0.0, "count": 0} for name in _METRIC_NAMES}

        for result in valid_results:
            metrics = result.get("metrics", {})

            # For each metric, sum non-NaN values and count them
            faithfulness = metrics.get("faithfulness", 0)
            if not _is_nan(faithfulness):
                metrics_data["faithfulness"]["sum"] += faithfulness
                metrics_data["faithfulness"]["count"] += 1

            answer_relevance = metrics.get("answer_relevance", 0)
            if not _is_nan(answer_relevance):
                metrics_data["answer_relevance"]["sum"] += answer_relevance
                metrics_data["answer_relevance"]["count"] += 1

            context_recall = metrics.get("context_recall", 0)
            if not _is_nan(context_recall):
                metrics_data["context_recall"]["sum"] += context_recall
                metrics_data["context_recall"]["count"] += 1

            context_precision = metrics.get("context_precision", 0)
            if not _is_nan(context_precision):
                metrics_data["context_precision"]["sum"] += context_precision
                metrics_data["context_precision"]["count"] += 1

            ragas_score = result.get("ragas_score", 0)
            if not _is_nan(ragas_score):
                metrics_data["ragas_score"]["sum"] += ragas_score
                metrics_data["ragas_score"]["count"] += 1

        # Calculate averages using actual counts for each metric
        avg_metrics = {}
        for metric_name, data in metrics_data.items():
            if data["count"] > 0:
                avg_val = data["sum"] / data["count"]
                avg_metrics[metric_name] = (
                    round(avg_val, 4) if not _is_nan(avg_val) else 0.0
                )
            else:
                avg_metrics[metric_name] = 0.0

        # Find min and max RAGAS scores (filter out NaN)
        ragas_scores = []
        for r in valid_results:
            score = r.get("ragas_score", 0)
            if _is_nan(score):
                continue  # Skip NaN values
            ragas_scores.append(score)

        min_score = min(ragas_scores) if ragas_scores else 0
        max_score = max(ragas_scores) if ragas_scores else 0

        stats = {
            "total_tests": total_tests,
            "successful_tests": successful_tests,
            "failed_tests": failed_tests,
            "success_rate": round(successful_tests / total_tests * 100, 2),
            "average_metrics": avg_metrics,
            "min_ragas_score": round(min_score, 4),
            "max_ragas_score": round(max_score, 4),
        }
        coverage_stats = self._calculate_source_coverage_stats(valid_results)
        if coverage_stats is not None:
            stats["source_coverage"] = coverage_stats
        return stats

    async def run(self) -> Dict[str, Any]:
        """Run complete evaluation pipeline"""

        start_time = time.time()

        # Evaluate responses
        results = await self.evaluate_responses()

        elapsed_time = time.time() - start_time

        # Calculate benchmark statistics
        benchmark_stats = self._calculate_benchmark_stats(results)

        # Save results
        summary = {
            "timestamp": datetime.now().isoformat(),
            "total_tests": len(results),
            "elapsed_time_seconds": round(elapsed_time, 2),
            "resumed_tests": getattr(self, "resumed_tests", 0),
            "benchmark_stats": benchmark_stats,
            "results": results,
        }

        # Display results table
        self._display_results_table(results)

        # One run id for both artifacts: a second boundary between the two
        # writes used to produce mismatched stems.
        run_id = self._new_run_id()

        # Save JSON results
        json_path = self.results_dir / f"results_{run_id}.json"
        # A metric RAGAS could not score is a NaN. It is written as null so
        # the file stays valid JSON; the returned summary keeps the NaN.
        with open(json_path, "w") as f:
            json.dump(_nan_to_null(summary), f, indent=2)

        # Export to CSV
        csv_path = self._export_to_csv(results, run_id)

        # Print summary
        logger.info("")
        logger.info("%s", "=" * 70)
        logger.info("📊 EVALUATION COMPLETE")
        logger.info("%s", "=" * 70)
        logger.info("Total Tests:    %s", len(results))
        logger.info("Successful:     %s", benchmark_stats["successful_tests"])
        logger.info("Failed:         %s", benchmark_stats["failed_tests"])
        logger.info("Success Rate:   %.2f%%", benchmark_stats["success_rate"])
        if summary["resumed_tests"]:
            logger.info(
                "Resumed:        %s (scored by an earlier run, from %s)",
                summary["resumed_tests"],
                self.checkpoint_path,
            )
        logger.info("Elapsed Time:   %.2f seconds", elapsed_time)
        # Resumed cases took no time in this run, so they are not averaged in.
        evaluated = len(results) - summary["resumed_tests"]
        if evaluated:
            logger.info("Avg Time/Test:  %.2f seconds", elapsed_time / evaluated)

        # Print benchmark metrics
        logger.info("")
        logger.info("%s", "=" * 70)
        logger.info("📈 BENCHMARK RESULTS (Average)")
        logger.info("%s", "=" * 70)
        avg = benchmark_stats["average_metrics"]
        logger.info("Average Faithfulness:      %.4f", avg["faithfulness"])
        logger.info("Average Answer Relevance:  %.4f", avg["answer_relevance"])
        logger.info("Average Context Recall:    %.4f", avg["context_recall"])
        logger.info("Average Context Precision: %.4f", avg["context_precision"])
        logger.info("Average RAGAS Score:       %.4f", avg["ragas_score"])
        logger.info("%s", "-" * 70)
        logger.info(
            "Min RAGAS Score:           %.4f",
            benchmark_stats["min_ragas_score"],
        )
        logger.info(
            "Max RAGAS Score:           %.4f",
            benchmark_stats["max_ragas_score"],
        )
        coverage_stats = benchmark_stats.get("source_coverage")
        if coverage_stats:
            average_recall = coverage_stats["average_document_recall"]
            logger.info(
                "Average Document Recall:   %s",
                "N/A" if average_recall is None else f"{average_recall:.4f}",
            )
            logger.info(
                "All Required Docs Hit:     %.2f%%",
                coverage_stats["all_required_documents_hit_rate"] * 100,
            )
            if "average_document_precision" in coverage_stats:
                logger.info(
                    "Average Document Precision: %.4f",
                    coverage_stats["average_document_precision"],
                )

        logger.info("")
        logger.info("%s", "=" * 70)
        logger.info("📁 GENERATED FILES")
        logger.info("%s", "=" * 70)
        logger.info("Results Dir:    %s", self.results_dir.absolute())
        logger.info("   • CSV:  %s", csv_path.name)
        logger.info("   • JSON: %s", json_path.name)
        logger.info("%s", "=" * 70)

        return summary


async def main():
    """
    Main entry point for RAGAS evaluation

    Command-line arguments:
        --dataset, -d: Path to test dataset JSON file (default: sample_dataset.json)
        --ragendpoint, -r: LightRAG API endpoint URL (default: http://localhost:9621 or $LIGHTRAG_API_URL)

    Usage:
        python lightrag/evaluation/eval_rag_quality.py
        python lightrag/evaluation/eval_rag_quality.py --dataset my_test.json
        python lightrag/evaluation/eval_rag_quality.py -d my_test.json -r http://localhost:9621
    """
    try:
        # Parse command-line arguments
        parser = argparse.ArgumentParser(
            description="RAGAS Evaluation Script for LightRAG System",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
Examples:
  # Use defaults
  python lightrag/evaluation/eval_rag_quality.py

  # Specify custom dataset
  python lightrag/evaluation/eval_rag_quality.py --dataset my_test.json

  # Specify custom RAG endpoint
  python lightrag/evaluation/eval_rag_quality.py --ragendpoint http://my-server.com:9621

  # Specify both
  python lightrag/evaluation/eval_rag_quality.py -d my_test.json -r http://localhost:9621

  # Resumable run: rerun the same command after an interruption
  python lightrag/evaluation/eval_rag_quality.py -d my_test.json --checkpoint run.jsonl
            """,
        )

        parser.add_argument(
            "--dataset",
            "-d",
            type=str,
            default=None,
            help="Path to test dataset JSON file (default: sample_dataset.json in evaluation directory)",
        )

        parser.add_argument(
            "--ragendpoint",
            "-r",
            type=str,
            default=None,
            help="LightRAG API endpoint URL (default: http://localhost:9621 or $LIGHTRAG_API_URL environment variable)",
        )

        parser.add_argument(
            "--checkpoint",
            "-c",
            type=str,
            default=None,
            help=(
                "JSONL file that records each finished case as it completes. "
                "Rerun with the same path to resume: scored cases are reused, "
                "failed and missing cases run again. Refused if the dataset or "
                "evaluation settings changed since the file was written."
            ),
        )

        args = parser.parse_args()

        logger.info("%s", "=" * 70)
        logger.info("🔍 RAGAS Evaluation - Using Real LightRAG API")
        logger.info("%s", "=" * 70)

        evaluator = RAGEvaluator(
            test_dataset_path=args.dataset,
            rag_api_url=args.ragendpoint,
            checkpoint_path=args.checkpoint,
        )
        await evaluator.run()
    except Exception as e:
        logger.exception("❌ Error: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())

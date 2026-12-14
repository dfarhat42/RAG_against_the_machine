"""Central configuration: constants and default settings.

Only constants live here. CLI arguments may override any default.
"""

from dataclasses import dataclass
from pathlib import Path

# Grader constraint (moulinette max_context_length). NOT a tuning knob.
HARD_MAX_CHUNK: int = 2000

# Overlap threshold used by the official recall@k (IoU > 0.05).
IOU_THRESHOLD: float = 0.05


@dataclass(frozen=True)
class Settings:
    """Default settings for the whole RAG pipeline.

    Frozen so a modified copy must be made with
    ``dataclasses.replace`` instead of mutating shared state.
    """

    # Paths (relative to the repository root, never resolved).
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    datasets_dir: Path = Path("data/datasets")
    output_dir: Path = Path("data/output")

    # Loader. Verify against the ground-truth datasets before trusting.
    allowed_extensions: frozenset[str] = frozenset(
        {".py", ".md", ".rst", ".txt"}
    )
    excluded_dirs: frozenset[str] = frozenset(
        {".git", "__pycache__", "node_modules", ".venv", "dist"}
    )
    max_file_size: int = 1_000_000  # bytes

    # Chunking.
    default_chunk_size: int = 2000
    min_chunk_size: int = 200  # merge anything smaller than this

    # Retrieval (BM25).
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    default_k: int = 10

    # Generation.
    model_name: str = "Qwen/Qwen3-0.6B"
    context_token_budget: int = 3000
    max_new_tokens: int = 320


DEFAULT_SETTINGS: Settings = Settings()


def validate_chunk_size(size: int) -> int:
    """Check a user-supplied chunk size against the hard cap.

    Args:
        size: Requested maximum chunk size in characters.

    Returns:
        The same size, if valid.

    Raises:
        ValueError: If size is not in [1, HARD_MAX_CHUNK].
    """
    if size < 1 or size > HARD_MAX_CHUNK:
        raise ValueError(
            f"max_chunk_size must be between 1 and {HARD_MAX_CHUNK}"
        )
    return size

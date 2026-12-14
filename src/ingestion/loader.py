import os
import logging
from src.models import Kind
from pathlib import Path
from src.config import DEFAULT_SETTINGS
from collections.abc import Iterator
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class SourceFile:
    file_path: str
    kind: Kind
    text: str


class LoaderError(Exception):
    """Raised when the corpus cannot be loaded."""


class CorpusLoader:
    def __init__(
        self,
        raw_dir: Path,
        allowed_extensions: frozenset[str] = (
            DEFAULT_SETTINGS.allowed_extensions),
        excluded_dirs: frozenset[str] = DEFAULT_SETTINGS.excluded_dirs,
        max_file_size: int = DEFAULT_SETTINGS.max_file_size,
    ) -> None:
        self.raw_dir = raw_dir
        self.allowed_extensions = allowed_extensions
        self.excluded_dirs = excluded_dirs
        self.max_file_size = max_file_size

    def list_files(self) -> list[Path]:
        if not self.raw_dir.is_dir():
            raise LoaderError(f"raw directory not found: {self.raw_dir}")
        results: list[Path] = []
        for root, dirs, files in os.walk(self.raw_dir):
            dirs[:] = [d for d in dirs if d not in self.excluded_dirs
                       and not d.startswith(".")]
            for name in files:
                path = Path(root) / name
                if self.is_wanted(path):
                    results.append(path)
        results.sort()
        if not results:
            raise LoaderError(f"no usable files in {self.raw_dir}")
        return results

    def is_wanted(self, path: Path) -> bool:
        if path.suffix.lower() not in self.allowed_extensions:
            return False
        try:
            size = path.stat().st_size
        except OSError:
            return False
        return 0 < size <= self.max_file_size

    def classify(self, path: Path) -> Kind:
        suffix = path.suffix.lower()
        if suffix == ".py":
            return Kind.CODE
        if suffix in [".md", ".rst", ".txt"]:
            return Kind.DOC
        raise ValueError(f"unsupported file type: {path}")

    def to_corpus_path(self, path: Path) -> str:
        """Return the path string the grader compares verbatim.

        Args:
            path: A file path produced by list_files.

        Returns:
            POSIX-style relative path, e.g. data/raw/vllm-0.10.1/docs/x.md.

        Raises:
            ValueError: If path is absolute or outside raw_dir.
        """
        if path.is_absolute() or not path.is_relative_to(self.raw_dir):
            raise ValueError(f"path outside corpus root: {path}")
        return path.as_posix()

    def read_text(self, path: Path) -> str | None:
        try:
            with open(path, encoding="utf-8", errors="replace",
                      newline="") as f:
                text = f.read()
        except OSError as e:
            logger.warning("skipping %s: %s", path, e)
            return None
        if "\x00" in text[:4096]:
            logger.warning("skipping binary file %s", path)
            return None
        return text

    def load(self) -> Iterator[SourceFile]:
        for file in self.list_files():
            text = self.read_text(file)
            if text:
                yield SourceFile(
                    file_path=self.to_corpus_path(file),
                    kind=self.classify(file),
                    text=text
                )

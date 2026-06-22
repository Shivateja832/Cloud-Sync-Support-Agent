"""
CloudSync Support Agent — Document Loaders
Handles Markdown and PDF ingestion with chunking.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Dict, Any

from src.config import DATA_DIR, setup_logging

logger = setup_logging()

Chunk = Dict[str, Any]


def load_markdown(path: Path) -> List[Chunk]:
    """Split a markdown file into header-level sections."""
    text = path.read_text(encoding="utf-8")
    sections = re.split(r"\n(?=#{1,3} )", text)
    chunks: List[Chunk] = []
    for i, section in enumerate(sections):
        section = section.strip()
        if len(section) < 50:
            continue
        m = re.match(r"^#{1,3} (.+)", section)
        heading = m.group(1) if m else f"Section {i + 1}"
        chunks.append({
            "text":    section,
            "source":  path.name,
            "section": heading,
            "page":    i + 1,
        })
    return chunks


def load_pdf(path: Path) -> List[Chunk]:
    """Extract text from a PDF using a sliding-window chunker."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        chunks: List[Chunk] = []
        for page_num, page in enumerate(reader.pages, 1):
            text  = page.extract_text() or ""
            words = text.split()
            window, overlap = 120, 20
            for start in range(0, max(1, len(words) - overlap), window - overlap):
                chunk_text = " ".join(words[start : start + window]).strip()
                if len(chunk_text) < 80:
                    continue
                chunks.append({
                    "text":    chunk_text,
                    "source":  path.name,
                    "section": f"Page {page_num}",
                    "page":    page_num,
                })
        return chunks
    except Exception as exc:
        logger.error("PDF load error %s: %s", path.name, exc)
        return []


def load_all_documents(data_dir: Path = DATA_DIR) -> List[Chunk]:
    """Load every .md and .pdf file from *data_dir* into chunks."""
    all_chunks: List[Chunk] = []
    if not data_dir.exists():
        logger.warning("Data directory not found: %s", data_dir)
        return all_chunks

    for path in sorted(data_dir.iterdir()):
        if path.suffix == ".md":
            all_chunks.extend(load_markdown(path))
        elif path.suffix == ".pdf":
            all_chunks.extend(load_pdf(path))

    logger.info("Loaded %d chunks from %s", len(all_chunks), data_dir)
    return all_chunks

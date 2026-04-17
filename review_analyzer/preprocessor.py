"""
preprocessor.py - Text cleaning and chunking utilities for review text.
"""

import re
import unicodedata
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Token estimation (no external dependency required)
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """
    Very rough token estimate: ~4 chars per token (OpenAI GPT heuristic).
    If tiktoken is available, use it for precision.
    """
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except ImportError:
        return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """
    Clean raw scraped text:
    - Normalize unicode (NFKC form)
    - Remove control characters / zero-width chars
    - Collapse excessive whitespace
    - Strip leading/trailing whitespace
    """
    if not text:
        return ""

    # Normalize unicode (handles ligatures, non-breaking spaces, etc.)
    text = unicodedata.normalize("NFKC", text)

    # Remove control characters except newlines and tabs
    text = re.sub(r"[^\S\n\t]+", " ", text)          # collapse horiz whitespace
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)  # ctrl chars
    text = re.sub(r"\u200b|\u200c|\u200d|\ufeff", "", text)         # zero-width

    # Collapse 3+ newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove lines that are pure boilerplate noise (common on e-commerce pages)
    noise_patterns = [
        r"^\s*(add to cart|add to wishlist|share|report abuse|see all reviews?)\s*$",
        r"^\s*\d+ people found this helpful\s*$",
        r"^\s*(helpful|not helpful|comment|report)\s*$",
        r"^\s*verified purchase\s*$",
        r"^\s*top (positive|critical) review\s*$",
    ]
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        if not any(re.match(p, line, re.IGNORECASE) for p in noise_patterns):
            cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)

    return text.strip()


# ---------------------------------------------------------------------------
# Chunking for long texts
# ---------------------------------------------------------------------------

def chunk_text(text: str, max_tokens: int = 800, overlap_tokens: int = 50) -> list[str]:
    """
    Split text into chunks of at most max_tokens tokens.
    Uses sentence boundaries when possible; falls back to word boundaries.
    Adds a small overlap between chunks to preserve context.
    """
    if estimate_tokens(text) <= max_tokens:
        return [text]

    # Split into sentences
    sentences = re.split(r"(?<=[.!?])\s+", text)

    chunks: list[str] = []
    current_chunk: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        s_tokens = estimate_tokens(sentence)

        # If a single sentence exceeds max_tokens, hard-split by words
        if s_tokens > max_tokens:
            words = sentence.split()
            for word in words:
                w_tokens = estimate_tokens(word + " ")
                if current_tokens + w_tokens > max_tokens and current_chunk:
                    chunks.append(" ".join(current_chunk))
                    # Keep overlap
                    overlap_words = current_chunk[-max(1, overlap_tokens // 5):]
                    current_chunk = overlap_words
                    current_tokens = estimate_tokens(" ".join(current_chunk))
                current_chunk.append(word)
                current_tokens += w_tokens
            continue

        if current_tokens + s_tokens > max_tokens and current_chunk:
            chunks.append(" ".join(current_chunk))
            # Overlap: keep last N tokens worth of sentences
            overlap_text = " ".join(current_chunk)
            overlap_sentences = []
            overlap_count = 0
            for prev_s in reversed(current_chunk):
                pt = estimate_tokens(prev_s)
                if overlap_count + pt <= overlap_tokens:
                    overlap_sentences.insert(0, prev_s)
                    overlap_count += pt
                else:
                    break
            current_chunk = overlap_sentences
            current_tokens = overlap_count

        current_chunk.append(sentence)
        current_tokens += s_tokens

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    logger.debug(f"Split text into {len(chunks)} chunk(s)")
    return chunks


def preprocess_review(text: str, max_tokens: int = 800) -> list[str]:
    """Full pipeline: clean → chunk. Returns list of processed chunks."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return chunk_text(cleaned, max_tokens=max_tokens)

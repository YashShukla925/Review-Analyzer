"""
tests/test_pipeline.py - Unit tests for the review analyser pipeline.

Run with:  python -m pytest tests/ -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from preprocessor import clean_text, chunk_text, estimate_tokens, preprocess_review
from storage import _flatten


# ---------------------------------------------------------------------------
# preprocessor tests
# ---------------------------------------------------------------------------

class TestCleanText:
    def test_removes_zero_width(self):
        dirty = "hello\u200b world\u200c"
        assert "\u200b" not in clean_text(dirty)
        assert "\u200c" not in clean_text(dirty)

    def test_collapses_whitespace(self):
        assert clean_text("hello    world") == "hello world"

    def test_strips_noise_lines(self):
        text = "Great product\nAdd to Cart\nReally loved it"
        cleaned = clean_text(text)
        assert "Add to Cart" not in cleaned
        assert "Great product" in cleaned

    def test_empty_input(self):
        assert clean_text("") == ""
        assert clean_text("   ") == ""

    def test_unicode_normalization(self):
        # Ligature fi → fi
        text = clean_text("\ufb01rst")
        assert text == "first"


class TestEstimateTokens:
    def test_short_text(self):
        assert estimate_tokens("hello") >= 1

    def test_longer_text(self):
        text = "word " * 100
        # Should be roughly 100 tokens
        assert 50 < estimate_tokens(text) < 200


class TestChunkText:
    def test_short_text_no_split(self):
        text = "This is a short review."
        chunks = chunk_text(text, max_tokens=200)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_long_text_splits(self):
        # ~300 words → should split at max_tokens=100
        text = "This is a sentence. " * 50
        chunks = chunk_text(text, max_tokens=100)
        assert len(chunks) > 1
        for chunk in chunks:
            assert estimate_tokens(chunk) <= 120  # small tolerance

    def test_chunks_cover_all_content(self):
        text = "apple banana cherry. " * 30
        chunks = chunk_text(text, max_tokens=80)
        # At minimum the first word should appear in first chunk
        assert "apple" in chunks[0]


class TestPreprocessReview:
    def test_returns_list(self):
        result = preprocess_review("Good book, really enjoyed it.")
        assert isinstance(result, list)
        assert len(result) >= 1

    def test_empty_returns_empty(self):
        result = preprocess_review("")
        assert result == []

    def test_boilerplate_stripped(self):
        text = "Great read\nVerified Purchase\nWould recommend"
        chunks = preprocess_review(text)
        full = " ".join(chunks)
        assert "Verified Purchase" not in full


# ---------------------------------------------------------------------------
# storage tests
# ---------------------------------------------------------------------------

class TestFlatten:
    def _make_record(self):
        return {
            "author": "Alice",
            "rating": 4.0,
            "date": "2024-01-01",
            "title": "Good book",
            "text": "Original text",
            "chunk_text": "Processed text",
            "analysis": {
                "sentiment": "positive",
                "score": 0.9,
                "summary": "A really good book.",
                "keywords": ["fun", "engaging"],
                "raw_response": '{"sentiment":"positive"}',
                "parse_error": None,
            },
        }

    def test_flat_keys_present(self):
        rec = self._make_record()
        flat = _flatten(rec)
        assert "llm_sentiment" in flat
        assert "llm_score" in flat
        assert "llm_summary" in flat
        assert "llm_keywords" in flat

    def test_analysis_key_removed(self):
        rec = self._make_record()
        flat = _flatten(rec)
        assert "analysis" not in flat

    def test_keywords_joined(self):
        rec = self._make_record()
        flat = _flatten(rec)
        assert flat["llm_keywords"] == "fun; engaging"

    def test_score_value(self):
        rec = self._make_record()
        flat = _flatten(rec)
        assert flat["llm_score"] == 0.9


# ---------------------------------------------------------------------------
# Integration smoke test (no network, no LLM)
# ---------------------------------------------------------------------------

class TestPipelineSmoke:
    def test_run_no_llm(self, tmp_path, monkeypatch):
        """Run the full pipeline with --no-llm against Books to Scrape (mocked)."""
        from unittest.mock import patch, MagicMock
        from scraper import Review

        fake_reviews = [
            Review(
                author="Test Author",
                rating=4.0,
                date="2024-01-01",
                title="Test Book",
                text="This is a wonderful test book with amazing content.",
                verified=False,
                source_url="http://example.com",
            )
        ]

        import main as m
        with patch.object(m, "scrape", return_value=fake_reviews):
            records = m.run_pipeline(
                url="http://example.com",
                output_dir=str(tmp_path),
                use_llm=False,
            )

        assert len(records) >= 1
        assert records[0]["author"] == "Test Author"
        assert records[0]["analysis"]["sentiment"] == "n/a"

        # Check files written
        csv_files = list(tmp_path.glob("*.csv"))
        json_files = list(tmp_path.glob("*.json"))
        assert len(csv_files) == 1
        assert len(json_files) == 1

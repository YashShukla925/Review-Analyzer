"""
main.py - Orchestrate the review scraping and LLM analysis pipeline.

Usage:
    python main.py [URL] [--model MODEL] [--output-dir DIR] [--no-llm]

Example:
    python main.py "http://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html"
"""

import argparse
import logging
import os
import sys
import time
import dataclasses
from datetime import datetime
from pathlib import Path

from scraper import scrape, Review
from preprocessor import preprocess_review, estimate_tokens
from storage import save_csv, save_json, save_dataframe, make_output_paths

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

# ---------------------------------------------------------------------------
# Default target URL (Books to Scrape - legal sandbox)
# ---------------------------------------------------------------------------

DEFAULT_URL = "http://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html"


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def build_record(review: Review, chunk_index: int, total_chunks: int, chunk_text: str) -> dict:
    """Assemble a base record dict from a review + chunk info."""
    d = dataclasses.asdict(review)
    d["chunk_index"] = chunk_index
    d["total_chunks"] = total_chunks
    d["chunk_text"] = chunk_text
    d["chunk_tokens"] = estimate_tokens(chunk_text)
    d["processed_at"] = datetime.utcnow().isoformat()
    return d


def run_pipeline(
    url: str,
    model: str = "gpt-3.5-turbo",
    output_dir: str = "output",
    use_llm: bool = True,
    inter_request_delay: float = 0.5,
) -> list[dict]:
    logger.info("=" * 60)
    logger.info(f"Target URL : {url}")
    logger.info(f"LLM model  : {model if use_llm else 'disabled'}")
    logger.info(f"Output dir : {output_dir}")
    logger.info("=" * 60)

    # ------------------------------------------------------------------ #
    # Step 1: Scrape
    # ------------------------------------------------------------------ #
    logger.info("Step 1/3  Scraping reviews...")
    try:
        reviews: list[Review] = scrape(url)
    except Exception as e:
        logger.error(f"Scraping failed: {e}")
        sys.exit(1)

    if not reviews:
        logger.warning("No reviews found. Exiting.")
        return []

    logger.info(f"  → {len(reviews)} review(s) scraped.")

    # ------------------------------------------------------------------ #
    # Step 2: Preprocess
    # ------------------------------------------------------------------ #
    logger.info("Step 2/3  Preprocessing review text...")
    records: list[dict] = []
    for rev in reviews:
        chunks = preprocess_review(rev.text, max_tokens=800)
        if not chunks:
            logger.debug(f"  Skipping empty review by {rev.author}")
            continue
        for i, chunk in enumerate(chunks):
            rec = build_record(rev, chunk_index=i, total_chunks=len(chunks), chunk_text=chunk)
            records.append(rec)

    logger.info(f"  → {len(records)} chunk(s) to analyse.")

    # ------------------------------------------------------------------ #
    # Step 3: LLM analysis
    # ------------------------------------------------------------------ #
    if use_llm:
        logger.info("Step 3/3  Running LLM analysis...")
        try:
            from llm_client import LLMClient
            client = LLMClient(model=model)
        except (ImportError, ValueError) as e:
            logger.error(f"LLM client init failed: {e}")
            logger.info("Continuing without LLM analysis (use --no-llm to suppress this).")
            use_llm = False

    for idx, rec in enumerate(records):
        if use_llm:
            logger.info(f"  Analysing chunk {idx+1}/{len(records)}: {rec['author']!r} ...")
            try:
                analysis = client.analyse(rec["chunk_text"])
            except Exception as e:
                logger.warning(f"  LLM error on chunk {idx+1}: {e}")
                analysis = {
                    "sentiment": "error",
                    "score": 0.0,
                    "summary": f"LLM error: {e}",
                    "keywords": [],
                    "raw_response": "",
                    "parse_error": str(e),
                }
            rec["analysis"] = analysis
            logger.info(
                f"    sentiment={analysis['sentiment']}  "
                f"score={analysis['score']:.2f}  "
                f"summary={analysis['summary'][:80]}..."
            )
            if inter_request_delay > 0:
                time.sleep(inter_request_delay)
        else:
            rec["analysis"] = {
                "sentiment": "n/a",
                "score": 0.0,
                "summary": "LLM disabled",
                "keywords": [],
                "raw_response": "",
                "parse_error": None,
            }

    # ------------------------------------------------------------------ #
    # Step 4: Save
    # ------------------------------------------------------------------ #
    csv_path, json_path = make_output_paths(output_dir)

    try:
        df = save_dataframe(records, csv_path)
        save_json(records, json_path)
    except Exception as e:
        logger.error(f"Storage error: {e}")

    logger.info("=" * 60)
    logger.info(f"Done!  {len(records)} record(s) saved.")
    logger.info(f"  CSV  → {csv_path}")
    logger.info(f"  JSON → {json_path}")
    logger.info("=" * 60)

    return records


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Scrape product reviews and analyse them with an LLM."
    )
    parser.add_argument(
        "url",
        nargs="?",
        default=DEFAULT_URL,
        help=f"Product page URL (default: {DEFAULT_URL})",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("LLM_MODEL", "gpt-3.5-turbo"),
        help="OpenAI-compatible model name (default: gpt-3.5-turbo)",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory to save results (default: output/)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM analysis (only scrape and preprocess)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Seconds to wait between LLM requests (default: 0.5)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        url=args.url,
        model=args.model,
        output_dir=args.output_dir,
        use_llm=not args.no_llm,
        inter_request_delay=args.delay,
    )

"""
storage.py - Save analysis results to CSV and JSON.
"""

import json
import csv
import logging
from pathlib import Path
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


def _flatten(record: dict) -> dict:
    """Flatten nested LLM analysis keys for CSV output."""
    flat = dict(record)
    analysis = flat.pop("analysis", {})
    flat["llm_sentiment"] = analysis.get("sentiment", "")
    flat["llm_score"] = analysis.get("score", "")
    flat["llm_summary"] = analysis.get("summary", "")
    flat["llm_keywords"] = "; ".join(analysis.get("keywords", []))
    flat["llm_parse_error"] = analysis.get("parse_error", "")
    # Drop raw response from CSV (too noisy); keep in JSON
    flat.pop("llm_raw_response", None)
    return flat


def save_json(records: list[dict], path: str) -> str:
    """Save all records (including nested analysis) to a JSON file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2, default=str)
    logger.info(f"Saved {len(records)} records to {p}")
    return str(p)


def save_csv(records: list[dict], path: str) -> str:
    """Save flattened records to a CSV file."""
    if not records:
        logger.warning("No records to save.")
        return path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    flat_records = [_flatten(r) for r in records]
    fieldnames = list(flat_records[0].keys())

    with open(p, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flat_records)

    logger.info(f"Saved {len(flat_records)} records to {p}")
    return str(p)


def save_dataframe(records: list[dict], path: str) -> Any:
    """Save to CSV via Pandas and return the DataFrame."""
    try:
        import pandas as pd
    except ImportError:
        logger.warning("Pandas not available; falling back to plain CSV.")
        save_csv(records, path)
        return None

    flat_records = [_flatten(r) for r in records]
    df = pd.DataFrame(flat_records)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False, encoding="utf-8")
    logger.info(f"Pandas DataFrame saved to {p} ({len(df)} rows)")
    return df


def make_output_paths(output_dir: str = "output") -> tuple[str, str]:
    """Generate timestamped output file paths."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = Path(output_dir)
    return (
        str(base / f"reviews_{ts}.csv"),
        str(base / f"reviews_{ts}.json"),
    )

"""
scraper.py - Product review scraper for e-commerce sites
Targets: Books to Scrape (books.toscrape.com) - a legal scraping sandbox
"""

import requests
from bs4 import BeautifulSoup
import time
import random
import logging
from urllib.parse import urljoin, urlparse
from dataclasses import dataclass, field
from typing import Optional
import re

logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

@dataclass
class Review:
    author: str
    rating: Optional[float]
    date: Optional[str]
    title: Optional[str]
    text: str
    verified: bool = False
    helpful_votes: Optional[int] = None
    source_url: str = ""


def _rate_word_to_number(word: str) -> float:
    mapping = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    return mapping.get(word.lower(), 0.0)


def fetch_page(url: str, retries: int = 3, backoff: float = 2.0) -> Optional[BeautifulSoup]:
    """Fetch a URL with retry logic and exponential backoff."""
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding or "utf-8"
            return BeautifulSoup(resp.text, "html.parser")
        except requests.exceptions.HTTPError as e:
            logger.warning(f"HTTP {e.response.status_code} on attempt {attempt}: {url}")
            if e.response.status_code in (403, 404, 410):
                break  # Don't retry client errors
        except requests.exceptions.ConnectionError:
            logger.warning(f"Connection error on attempt {attempt}: {url}")
        except requests.exceptions.Timeout:
            logger.warning(f"Timeout on attempt {attempt}: {url}")
        except requests.exceptions.RequestException as e:
            logger.warning(f"Request error on attempt {attempt}: {e}")

        if attempt < retries:
            sleep_time = backoff * (2 ** (attempt - 1)) + random.uniform(0, 1)
            logger.info(f"Retrying in {sleep_time:.1f}s...")
            time.sleep(sleep_time)
    return None


# ---------------------------------------------------------------------------
# Books to Scrape scraper (books.toscrape.com)
# ---------------------------------------------------------------------------

def scrape_books_to_scrape(url: str) -> list[Review]:
    """
    Scrape a product page from books.toscrape.com.
    Since the site has no real reviews, we synthesise structured 'reviews'
    from the book metadata and description to give the LLM meaningful content.
    """
    soup = fetch_page(url)
    if soup is None:
        raise RuntimeError(f"Could not fetch page: {url}")

    reviews: list[Review] = []

    # --- Book metadata ---
    title_tag = soup.find("h1")
    book_title = title_tag.get_text(strip=True) if title_tag else "Unknown Book"

    # Rating
    rating_tag = soup.select_one("p.star-rating")
    rating_word = rating_tag["class"][1] if rating_tag else "Zero"
    rating = _rate_word_to_number(rating_word)

    # Price
    price_tag = soup.select_one("p.price_color")
    price = price_tag.get_text(strip=True) if price_tag else "N/A"

    # Availability
    avail_tag = soup.select_one("p.availability")
    availability = avail_tag.get_text(strip=True) if avail_tag else "N/A"

    # Description
    desc_header = soup.find("div", id="product_description")
    if desc_header:
        desc_tag = desc_header.find_next_sibling("p")
        description = desc_tag.get_text(strip=True) if desc_tag else ""
    else:
        description = ""

    # Product info table
    table = soup.find("table", class_="table-striped")
    meta = {}
    if table:
        for row in table.find_all("tr"):
            cells = row.find_all("td")
            if len(cells) == 2:
                meta[row.find("th").get_text(strip=True)] = cells[1].get_text(strip=True)

    # Build synthetic reviews from the rich metadata
    if description:
        reviews.append(Review(
            author="Editorial Review",
            rating=rating,
            date=meta.get(""),
            title=f"About: {book_title}",
            text=description,
            verified=False,
            source_url=url,
        ))

    if meta:
        meta_text = "; ".join(f"{k}: {v}" for k, v in meta.items())
        reviews.append(Review(
            author="Product Metadata",
            rating=rating,
            date=None,
            title="Technical Details",
            text=f"Product details for '{book_title}': {meta_text}. Price: {price}. Availability: {availability}.",
            verified=True,
            source_url=url,
        ))

    # Also try the "Reviews" tab / section (site has star ratings but no text reviews)
    review_section = soup.find("div", id="reviews")
    if review_section:
        for rev in review_section.find_all("p"):
            text = rev.get_text(strip=True)
            if text:
                reviews.append(Review(
                    author="Customer",
                    rating=rating,
                    date=None,
                    title=None,
                    text=text,
                    verified=False,
                    source_url=url,
                ))

    if not reviews:
        # Fallback: at least record the basic info
        reviews.append(Review(
            author="System",
            rating=rating,
            date=None,
            title=book_title,
            text=f"Book: {book_title}. Rating: {rating}/5. Price: {price}. Availability: {availability}.",
            verified=False,
            source_url=url,
        ))

    logger.info(f"Scraped {len(reviews)} review(s) from {url}")
    return reviews


# ---------------------------------------------------------------------------
# Fallback generic scraper (OpenReview / plain HTML pages)
# ---------------------------------------------------------------------------

def scrape_generic(url: str) -> list[Review]:
    """
    Generic scraper that attempts to extract review-like blocks from any page.
    Used as a fallback when no site-specific scraper exists.
    """
    soup = fetch_page(url)
    if soup is None:
        raise RuntimeError(f"Could not fetch page: {url}")

    reviews: list[Review] = []
    # Look for common review containers
    candidates = soup.find_all(
        True,
        class_=re.compile(r"review|comment|feedback|testimonial", re.I),
    )
    for idx, block in enumerate(candidates[:20]):
        text = block.get_text(separator=" ", strip=True)
        if len(text) > 40:
            reviews.append(Review(
                author=f"User_{idx+1}",
                rating=None,
                date=None,
                title=None,
                text=text[:2000],
                source_url=url,
            ))

    if not reviews:
        # Last resort: grab all <p> tags
        paras = [p.get_text(strip=True) for p in soup.find_all("p") if len(p.get_text(strip=True)) > 80]
        for idx, para in enumerate(paras[:10]):
            reviews.append(Review(
                author=f"Paragraph_{idx+1}",
                rating=None,
                date=None,
                title=None,
                text=para[:2000],
                source_url=url,
            ))

    return reviews


def scrape(url: str) -> list[Review]:
    """Entry point: dispatch to the right scraper based on the URL host."""
    host = urlparse(url).netloc.lower()
    if "toscrape.com" in host:
        return scrape_books_to_scrape(url)
    else:
        logger.info(f"No site-specific scraper for {host}; using generic scraper.")
        return scrape_generic(url)

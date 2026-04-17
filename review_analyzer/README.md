# Product Review Analyser

A Python pipeline that **scrapes product reviews**, **preprocesses text**, **analyses sentiment via an LLM**, and **stores results** as CSV + JSON.

---

## Chosen Product URL

```
http://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html
```

**Why this site?**  
`books.toscrape.com` is a *purpose-built scraping sandbox* — publicly available, no robots.txt restrictions, legally safe for demonstration, and no authentication walls. It provides rich product metadata (ratings, descriptions, pricing, availability) that gives the LLM meaningful content to analyse. Real e-commerce sites (Amazon, Best Buy) actively block scrapers and terms-of-service prohibit it; this choice keeps the demo legal and reproducible.

---

## Project Structure

```
review_analyzer/
├── main.py            # CLI entry point & pipeline orchestrator
├── scraper.py         # Web scraper (Books to Scrape + generic fallback)
├── preprocessor.py    # Text cleaning, token estimation, chunking
├── llm_client.py      # OpenAI-compatible LLM wrapper with retry/rate-limit logic
├── storage.py         # CSV, JSON, and Pandas DataFrame output
├── requirements.txt   # All Python dependencies
├── tests/
│   └── test_pipeline.py  # Unit + integration tests
└── output/            # Auto-created; results saved here
```

---

## Setup

### 1. Clone & install dependencies

```bash
git clone <your-repo-url>
cd review_analyzer
pip install -r requirements.txt
```

### 2. Set environment variables

**Required** (for LLM analysis):
```bash
export OPENAI_API_KEY="sk-..."
```

**Optional** (use a different provider):
```bash
# Use a local Ollama server
export OPENAI_BASE_URL="http://localhost:11434/v1"
export LLM_MODEL="llama3"

# Use Together AI
export OPENAI_BASE_URL="https://api.together.xyz/v1"
export OPENAI_API_KEY="<together-api-key>"
export LLM_MODEL="mistralai/Mixtral-8x7B-Instruct-v0.1"
```

---

## Running the Application

### Basic usage (default URL):
```bash
python main.py
```

### Custom URL:
```bash
python main.py "http://books.toscrape.com/catalogue/sharp-objects_997/index.html"
```

### Options:
```
python main.py [URL] [OPTIONS]

Options:
  --model MODEL       LLM model name (default: gpt-3.5-turbo)
  --output-dir DIR    Where to save results (default: output/)
  --no-llm            Skip LLM analysis (scrape + preprocess only)
  --delay SECONDS     Pause between LLM requests (default: 0.5)
```

### Example with all options:
```bash
python main.py \
  "http://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html" \
  --model gpt-4o-mini \
  --output-dir results/ \
  --delay 1.0
```

### Run without an API key (scrape & preprocess only):
```bash
python main.py --no-llm
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```

---

## Output Format

Results are saved in `output/` as both CSV and JSON, with a timestamp in the filename:

### CSV columns:
| Column | Description |
|---|---|
| `author` | Review author / metadata source |
| `rating` | Star rating (1–5, if available) |
| `date` | Review date |
| `title` | Review title |
| `text` | Original review text |
| `chunk_text` | Preprocessed chunk sent to the LLM |
| `chunk_index` | Chunk number (for long reviews) |
| `total_chunks` | Total chunks for this review |
| `chunk_tokens` | Estimated token count |
| `llm_sentiment` | `positive` / `negative` / `neutral` / `mixed` |
| `llm_score` | Sentiment confidence (0.0–1.0) |
| `llm_summary` | 1–3 sentence LLM summary |
| `llm_keywords` | Semicolon-separated keywords |
| `processed_at` | UTC timestamp |

### JSON:
The JSON file contains the full records including the raw LLM response, useful for debugging.

---

## Design Choices

### Scraper
- **Site-specific scraper** for `books.toscrape.com` extracts rich metadata (description, rating, price, product table) as structured "review" content.
- **Generic fallback** uses CSS class pattern matching to find review-like blocks on any other page.
- Retries with **exponential back-off** (up to 3 attempts) for transient network errors; does not retry on 403/404.
- Custom `User-Agent` header to appear as a normal browser request.

### Preprocessor
- **Unicode normalisation** (NFKC) handles encoding quirks (ligatures, non-breaking spaces, curly quotes).
- **Noise line removal** strips boilerplate like "Add to Cart", "Verified Purchase", vote counts.
- **Sentence-aware chunking** keeps chunks under `max_tokens` with a small overlap to preserve context at boundaries.
- Token counting uses `tiktoken` (if installed) or falls back to the `len/4` heuristic — no hard dependency.

### LLM Client
- Wraps the official `openai` Python library and works with **any OpenAI-compatible endpoint** via `OPENAI_BASE_URL`.
- Returns a **structured JSON response** (sentiment, score, summary, keywords) enforced via the system prompt.
- Handles `RateLimitError` (with `Retry-After` header), `APITimeoutError`, `APIConnectionError`, and 5xx server errors with separate back-off strategies.
- Parse failures fall back gracefully: raw LLM text is stored as the summary.

### Storage
- Saves both **CSV** (flat, easy to open in Excel/Sheets) and **JSON** (nested, full fidelity).
- Also returns a **Pandas DataFrame** for programmatic downstream use.
- Filenames include a UTC timestamp to prevent overwrites between runs.

---

## Limitations

1. **books.toscrape.com has no real user reviews** — only editorial descriptions and metadata. The scraped "reviews" are structured product info, giving the LLM meaningful but synthetic content.
2. **Real e-commerce sites (Amazon, Best Buy)** actively block automated scraping (CAPTCHAs, Cloudflare, dynamic JS rendering). Scraping them reliably would require Playwright/Selenium + proxy rotation, which is out of scope.
3. **Token counting** is approximate unless `tiktoken` is installed (only precise for OpenAI models).
4. **Rate limits**: the `--delay` flag adds a pause between requests; for large datasets consider batching or async I/O.
5. **LLM JSON compliance**: some models occasionally ignore the system prompt and return prose; the parser falls back gracefully but the structured fields will be empty.

---

## Environment Variables Reference

| Variable | Required | Default | Description |
|---|---|---|---|
| `OPENAI_API_KEY` | Yes (for LLM) | — | API key for OpenAI or compatible provider |
| `OPENAI_BASE_URL` | No | OpenAI default | Override API base URL (e.g. Ollama, Together) |
| `LLM_MODEL` | No | `gpt-3.5-turbo` | Model name override |

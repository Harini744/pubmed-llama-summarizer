"""
pubmed_summarizer.py
--------------------
Production-ready script to:
  1. Parse and clean messy PubMed JSON data
  2. Send each valid abstract to a local LLM API (vLLM / Llama 3.3 70B)
  3. Print a one-sentence clinical outcome summary for each study

Author: Candidate Submission
Target Server: http://192.168.1.100:8000/v1/chat/completions
"""

import json
import logging
import time
from typing import Optional
import requests
# Configuration
API_URL = "http://192.168.1.100:8000/v1/chat/completions"
MODEL_NAME = "meta-llama/Llama-3.3-70B-Instruct"

# Timeout tuple: (connection_timeout_seconds, read_timeout_seconds)
# The read timeout is set to 60 s so that a 45-second server response
# is handled gracefully — the script waits, then raises requests.Timeout
# only if the server exceeds this limit.
REQUEST_TIMEOUT = (10, 60)

MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 5   # wait between retries on transient failures
# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)
# Raw messy JSON (embedded here; could also be read from a file)
RAW_JSON = """
[
  {
    "id": "PMID:349281",
    "ArticleTitle": "Efficacy of Drug X in severe cardiac failure.",
    "abstract_text": "We tested 500 patients. The drug worked in 40% of cases but caused nausea.",
    "authorList": ["Smith, J", "Doe, A"]
  },
  {
    "id": 8829102,
    "title": null,
    "Abstract": "Null hypothesis rejected. No significant improvement noted in cohort B vs placebo.",
    "authors": "Unknown"
  },
  {
    "id": "ERR_NOT_FOUND",
    "ArticleTitle": "Corrupted Entry",
    "abstract_text": null
  }
]
"""
# Step 1 — Parse & Clean
def normalize_id(raw_id) -> str:
    """Convert any id value to a string and flag obviously corrupt ones."""
    sid = str(raw_id).strip()
    if sid.upper().startswith("ERR") or sid == "" or sid.lower() == "none":
        return f"CORRUPT:{sid}"
    return sid

def extract_title(entry: dict) -> Optional[str]:
    """
    The title field has at least three different key names in the wild data:
    'ArticleTitle', 'title'. Return the first non-null, non-empty value found.
    """
    for key in ("ArticleTitle", "title", "article_title", "Title"):
        val = entry.get(key)
        if val and str(val).strip().lower() not in ("null", "none", ""):
            return str(val).strip()
    return None

def extract_abstract(entry: dict) -> Optional[str]:
    """
    Similarly, 'abstract_text' and 'Abstract' are both used.
    Return the first valid value.
    """
    for key in ("abstract_text", "Abstract", "abstract", "AbstractText"):
        val = entry.get(key)
        if val and str(val).strip().lower() not in ("null", "none", ""):
            return str(val).strip()
    return None

def extract_authors(entry: dict) -> str:
    """Normalise author field — list or string — to a readable string."""
    for key in ("authorList", "authors", "author_list", "Authors"):
        val = entry.get(key)
        if val is None:
            continue
        if isinstance(val, list):
            cleaned = [str(a).strip() for a in val if a]
            return ", ".join(cleaned) if cleaned else "Unknown"
        if isinstance(val, str) and val.strip().lower() not in ("null", "none", ""):
            return val.strip()
    return "Unknown"


class CleanedAbstract:
    """Represents a fully validated, cleaned PubMed record."""

    def __init__(self, pmid: str, title: str, abstract: str, authors: str):
        self.pmid = pmid
        self.title = title
        self.abstract = abstract
        self.authors = authors

    def __repr__(self):
        return (
            f"CleanedAbstract(pmid={self.pmid!r}, "
            f"title={self.title[:40]!r}..., "
            f"authors={self.authors!r})"
        )


def clean_records(raw_json_string: str) -> tuple[list[CleanedAbstract], list[dict]]:
    """
    Parse the raw JSON string and return:
      - valid   : list[CleanedAbstract]  — records ready for the LLM
      - skipped : list[dict]             — records that were dropped and why
    """
    skipped = []

    # ---- Parse JSON --------------------------------------------------------
    try:
        entries = json.loads(raw_json_string)
    except json.JSONDecodeError as exc:
        log.error("Failed to parse JSON input: %s", exc)
        raise

    if not isinstance(entries, list):
        raise ValueError("Expected a JSON array at the top level.")

    valid: list[CleanedAbstract] = []

    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            skipped.append({"index": i, "reason": "Entry is not a JSON object", "raw": entry})
            log.warning("Skipping entry %d — not a dict.", i)
            continue

        # --- ID ---
        raw_id = entry.get("id", f"INDEX:{i}")
        pmid = normalize_id(raw_id)
        if pmid.startswith("CORRUPT:"):
            skipped.append({"index": i, "reason": f"Corrupt ID: {pmid}", "raw": entry})
            log.warning("Skipping entry %d — corrupt id '%s'.", i, pmid)
            continue

        # --- Abstract (mandatory) ---
        abstract = extract_abstract(entry)
        if abstract is None:
            skipped.append({"index": i, "reason": "Missing or null abstract", "pmid": pmid, "raw": entry})
            log.warning("Skipping PMID %s — no usable abstract.", pmid)
            continue

        # --- Title (optional but noted) ---
        title = extract_title(entry)
        if title is None:
            title = "Untitled Study"
            log.info("PMID %s has no title; using placeholder.", pmid)

        # --- Authors (optional) ---
        authors = extract_authors(entry)

        valid.append(CleanedAbstract(pmid=pmid, title=title, abstract=abstract, authors=authors))
        log.info("Cleaned record: PMID=%s | Title='%s'", pmid, title[:60])

    log.info("Cleaning complete — %d valid, %d skipped.", len(valid), len(skipped))
    return valid, skipped


# ---------------------------------------------------------------------------
# Step 2 — Build LLM payload
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a clinical research assistant. "
    "When given a medical study abstract, reply with exactly ONE sentence "
    "summarizing the clinical outcome. Do not add any preamble or explanation."
)


def build_payload(record: CleanedAbstract) -> dict:
    user_message = (
        f"Title: {record.title}\n"
        f"Authors: {record.authors}\n\n"
        f"Abstract:\n{record.abstract}\n\n"
        "Summarize the clinical outcome of this study in one sentence."
    )
    return {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        "temperature": 0.2,   # low temperature for factual, consistent output
        "max_tokens": 150,
    }


# ---------------------------------------------------------------------------
# Step 3 — Send request with retry logic
# ---------------------------------------------------------------------------

def call_llm(payload: dict, pmid: str) -> Optional[str]:
    """
    POST the payload to the local vLLM server.

    Retry behaviour:
      - requests.Timeout      : server took > READ_TIMEOUT seconds → retry
      - requests.ConnectionError : server unreachable / dropped conn → retry
      - HTTP 5xx              : server-side error → retry
      - HTTP 4xx              : client error (bad payload) → do NOT retry

    If the server takes 45 s but is < READ_TIMEOUT (60 s), the script
    simply waits and processes the response normally — no error is raised.
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            log.info("PMID %s — sending request (attempt %d/%d).", pmid, attempt, MAX_RETRIES)
            response = requests.post(
                API_URL,
                json=payload,
                timeout=REQUEST_TIMEOUT,   # (connect=10s, read=60s)
                headers={"Content-Type": "application/json"},
            )

            # ---- HTTP-level errors ----------------------------------------
            if response.status_code == 200:
                data = response.json()
                summary = data["choices"][0]["message"]["content"].strip()
                log.info("PMID %s — summary received.", pmid)
                return summary

            elif 400 <= response.status_code < 500:
                # Client error — retrying won't help
                log.error(
                    "PMID %s — HTTP %d (client error). Body: %s",
                    pmid, response.status_code, response.text[:200],
                )
                return None

            else:
                # 5xx — server error, worth retrying
                log.warning(
                    "PMID %s — HTTP %d (server error) on attempt %d.",
                    pmid, response.status_code, attempt,
                )

        except requests.exceptions.Timeout:
            # This fires only if the server exceeds READ_TIMEOUT (60 s).
            # A 45-second response would NOT trigger this — the script just
            # waits patiently and continues normally.
            log.warning(
                "PMID %s — Request timed out on attempt %d (timeout=%s s).",
                pmid, attempt, REQUEST_TIMEOUT,
            )

        except requests.exceptions.ConnectionError as exc:
            log.warning(
                "PMID %s — Connection error on attempt %d: %s",
                pmid, attempt, exc,
            )

        except (KeyError, IndexError, ValueError) as exc:
            log.error("PMID %s — Unexpected response format: %s", pmid, exc)
            return None   # malformed response — no point retrying

        # Back-off before the next retry (skip sleep after the last attempt)
        if attempt < MAX_RETRIES:
            log.info("Waiting %d s before retry…", RETRY_BACKOFF_SECONDS)
            time.sleep(RETRY_BACKOFF_SECONDS)

    log.error("PMID %s — All %d attempts failed.", pmid, MAX_RETRIES)
    return None


# ---------------------------------------------------------------------------
# Step 4 — Orchestrate everything
# ---------------------------------------------------------------------------

def main():
    log.info("=== PubMed Abstract Summariser — Starting ===")

    # --- Clean data ---------------------------------------------------------
    valid_records, skipped_records = clean_records(RAW_JSON)

    if skipped_records:
        log.warning("Skipped %d record(s):", len(skipped_records))
        for s in skipped_records:
            log.warning("  → %s", s)

    if not valid_records:
        log.error("No valid records to process. Exiting.")
        return

    # --- Process each record ------------------------------------------------
    results = []
    for record in valid_records:
        payload = build_payload(record)
        summary = call_llm(payload, record.pmid)
        results.append({
            "pmid":    record.pmid,
            "title":   record.title,
            "authors": record.authors,
            "summary": summary if summary else "⚠ Summary unavailable (API error).",
        })

    # --- Print final output -------------------------------------------------
    print("\n" + "=" * 70)
    print("CLINICAL OUTCOME SUMMARIES")
    print("=" * 70)
    for r in results:
        print(f"\nPMID    : {r['pmid']}")
        print(f"Title   : {r['title']}")
        print(f"Authors : {r['authors']}")
        print(f"Summary : {r['summary']}")
        print("-" * 70)

    log.info("=== Done. Processed %d record(s). ===", len(results))


if __name__ == "__main__":
    main()
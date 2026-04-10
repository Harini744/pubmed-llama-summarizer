# PubMed Clinical Outcome Summarizer

## Overview

This project parses messy PubMed-style JSON data, cleans corrupted and inconsistent entries, and sends valid abstracts to a locally hosted Llama 3.3 70B model using an OpenAI-compatible API. The model returns a one-sentence clinical outcome summary for each study.

---

## Features

* Cleans messy and inconsistent JSON fields
* Handles missing titles, abstracts, and authors
* Skips corrupted records safely
* Normalizes author formats
* Builds structured prompts for LLM inference
* Implements retry logic for connection failures
* Handles server timeouts gracefully (up to 60 seconds)
* Prevents crashes when the API is unavailable
* Designed for local inference on GPU infrastructure

---

## Project Structure

```
pubmed-llama-summarizer/
│
├── pubmed_summarizer.py
├── README.md
```

---

## Requirements

* Python 3.8+
* requests library

Install dependency:

```
pip install requests
```

---

## Running the Script

```
python pubmed_summarizer.py
```

---

## Workflow

1. Load messy PubMed JSON data
2. Clean and normalize fields (title, abstract, authors)
3. Skip corrupted entries
4. Build prompt for LLM summarization
5. Send POST request to local API endpoint
6. Handle timeout and retry logic
7. Print one-sentence clinical outcome summaries

---

## API Endpoint

The script sends requests to:

```
http://192.168.1.100:8000/v1/chat/completions
```

---

## Timeout Handling

* Connection timeout: 10 seconds
* Read timeout: 60 seconds
* Retries: 3 attempts
* Handles connection drops and server delays

If the server takes up to 45 seconds, the script waits and processes normally.
If the server exceeds the timeout, retry logic is triggered.

---

## OOM-Safe Docker Command (vLLM)

```
docker run --gpus all \
-v ~/.cache/huggingface:/root/.cache/huggingface \
-p 8000:8000 \
--ipc=host \
--name llama-vllm \
vllm/vllm-openai:latest \
--model meta-llama/Llama-3.3-70B-Instruct \
--tensor-parallel-size 8 \
--gpu-memory-utilization 0.85 \
--max-model-len 4096 \
--max-num-seqs 8 \
--dtype bfloat16
```

---

## Cleaning Logic

The script:

* Merges `ArticleTitle` and `title`
* Merges `abstract_text` and `Abstract`
* Converts author strings to list format
* Skips entries with null abstracts
* Filters corrupted IDs
* Logs skipped records


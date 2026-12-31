# Information Retrieval Search Engine on Wikipedia Corpus

A search engine over the full English Wikipedia (6,348,910 articles). The body index is built with
PySpark on Google Cloud Dataproc. All indexes are stored in Cloud Storage and served by a Flask API.

Final project of the Information Retrieval course at Ben-Gurion University (winter 2025-2026), done
by a team of two. The course staff provided the original `inverted_index_gcp.py` and the templates
of the server, the Colab notebook and the deployment scripts.

## Endpoints

| Endpoint | Returns |
|---|---|
| `GET /search?query=...` | Top 100 articles by number of distinct query words in the title. Ties are broken by PageRank, then by page views. |
| `GET /search_title?query=...` | All articles with a query word in the title, by number of distinct query words. |
| `GET /search_body?query=...` | Top 100 articles by TF-IDF cosine similarity between the query and the article body. |
| `GET /search_anchor?query=...` | All articles with a query word in the text of links to them, by number of query words. Off by default. |
| `POST /get_pagerank` | PageRank of every article id in a JSON list. |
| `POST /get_pageview` | Page views in August 2021 of every article id in a JSON list. |

The search endpoints return a JSON list of `[article id, title]`.

Two environment variables turn on the experimental parts:

- `USE_COMBINED_SEARCH=1` makes `/search` add up body similarity, title matches and PageRank.
- `ENABLE_ANCHOR=1` turns on the anchor text index, for `/search_anchor` and the combined search.
  The index is split into 60 parts. A table says which parts contain a word, and only those are
  read, in parallel. It is off by default because it made the VM run out of memory.

## Results

MAP@10 on the 30 queries in `queries_train.json`:

| Endpoint | MAP@10 |
|---|---|
| `/search` | 0.2748 |
| `/search_title` | 0.2167 |

`/search_body` and the combined search were measured at 0.0000 and about 0.0004, but two bugs made
those results meaningless:

- `index.pkl` came from a different indexing run than the posting files, so the server read the
  postings of the wrong words.
- The score was divided by the norm of the matching words instead of the whole article, which gave
  every result of a one-word query the same score.

Both are fixed in the code. The two modes have not been measured again yet.

## How the data is built

| Data in the bucket | Built by |
|---|---|
| `postings_gcp/`, the body index | `build_body_index.py`, a PySpark job. 495,515 words and 1.05 billion postings, 5.9 GiB in 124 buckets. Words that appear in 50 articles or fewer are left out. |
| `artifacts/body_doc_norms.npz`, the TF-IDF vector length of every article | `prepare_body_index.py`. Run it after every indexing run. It also makes sure that `index.pkl` matches the posting files. |
| `title_postings_gcp/`, the title index, and `artifacts/id2title.pickle` | `run_frontend_in_colab.ipynb`. The title index cells need the version of `inverted_index_gcp.py` in commit `d239b28`. |
| `artifacts/pagerank.pickle`, `artifacts/pageview_aug2021.pickle`, `anchor_parts/` | Not in this repository. |

## Files

| File | Purpose |
|---|---|
| `search_frontend.py` | The Flask server: loads the indexes, ranks, answers the endpoints |
| `inverted_index_gcp.py` | The index format: writes and reads posting lists in Cloud Storage |
| `build_body_index.py`, `prepare_body_index.py` | Build the body index, see above |
| `run_frontend_in_colab.ipynb` | Builds the title index and runs the server in Colab |
| `run_frontend_in_gcp.sh`, `startup_script_gcp.sh`, `systemd/` | Run the server on a Compute Engine VM |
| `test_search_frontend.py` | Tests |
| `queries_train.json` | Training queries with their relevant article ids |

## Running it

The server reads the indexes from the bucket named in `BUCKET_NAME` and needs a Google Cloud login
that has access to it. The original bucket and server are offline.

```bash
pip install flask nltk numpy pandas google-cloud-storage
gcloud auth application-default login
python search_frontend.py
```

It listens on port 8080. In another terminal:

```bash
curl "http://127.0.0.1:8080/search?query=great+fire+of+london"
```

The tests use a small index in memory and need no Google Cloud access:

```bash
pip install pytest
python -m pytest
```

## Quick VM Commands

Start the VM:
```bash
gcloud compute instances start ir-frontend-1 --zone us-central1-c
```

Connect to the VM:
```bash
gcloud compute ssh ubuntu@ir-frontend-1 --zone us-central1-c --tunnel-through-iap
```

Stop the VM:
```bash
gcloud compute instances stop ir-frontend-1 --zone us-central1-c
```

"""
Prepares the body index for serving. Run it after every run of the indexing job.

1. Makes index.pkl point into the posting files that are in the bucket now. The job can write the
   terms in another order on every run, and with an index.pkl from another run the server reads
   the postings of the wrong words. The *_posting_locs.pickle files are always written together
   with the posting files, so the right positions come from there.
2. Computes the norm (TF-IDF vector length) of every article, which cosine similarity needs, and
   uploads them to artifacts/body_doc_norms.npz.

Step 2 reads the whole index, about 6 GB, and needs about 2 GB of memory. Run it close to the
bucket, for example on the VM:

    python prepare_body_index.py
"""
import io
import math
import pickle
from functools import lru_cache

import numpy as np
from google.cloud import storage

import search_frontend as se
from inverted_index_gcp import TUPLE_SIZE

# one posting as InvertedIndex stores it: 4 bytes of doc id, then 2 bytes of term frequency
POSTING = np.dtype([("doc_id", ">u4"), ("tf", ">u2")])


def update_posting_locs(index, bucket):
    """Takes the position of every term from the *_posting_locs.pickle files. Returns True if any changed."""
    locs = {}
    for blob in bucket.list_blobs(prefix=f"{se.BODY_BASE_DIR}/"):
        if blob.name.endswith("_posting_locs.pickle"):
            locs.update(pickle.loads(blob.download_as_bytes()))
    if locs.keys() != index.df.keys():
        raise SystemExit("index.pkl and the posting files do not have the same terms, run the indexing job again")
    changed = locs != dict(index.posting_locs)
    index.posting_locs = locs
    return changed


def iter_postings(index, read_file):
    """Yields (term, postings) for the whole index, ordered so that every file is read only once."""
    read_file = lru_cache(maxsize=2)(read_file)
    # like the server, keep only the file name: locations may hold the path of a temporary folder
    locs = {t: [(str(f).split("/")[-1], offset) for f, offset in l] for t, l in index.posting_locs.items()}
    for term in sorted(locs, key=locs.get):
        remaining = index.df[term] * TUPLE_SIZE
        chunks = []
        for f_name, offset in locs[term]:
            chunk = read_file(f_name)[offset:offset + remaining]
            chunks.append(chunk)
            remaining -= len(chunk)
        yield term, np.frombuffer(b"".join(chunks), dtype=POSTING)


def doc_norms(index, read_file, n_docs):
    """Returns (sorted doc ids, norm of each doc). read_file(name) returns the bytes of a posting file."""
    squares = np.zeros(1)  # position = doc id
    missing = 0
    for i, (term, postings) in enumerate(iter_postings(index, read_file), 1):
        missing += index.df[term] - len(postings)
        if len(postings):
            doc_ids = postings["doc_id"].astype(np.int64)
            if (np.diff(doc_ids) <= 0).any():  # posting lists are sorted, so this is not one posting list
                raise SystemExit(f"index.pkl does not match the posting files (term {term!r})")
            # same weights as search_frontend._body_scores
            weights = (1.0 + np.log10(postings["tf"].astype(np.float64))) * math.log10(n_docs / index.df[term])
            if doc_ids[-1] >= len(squares):
                squares.resize(doc_ids[-1] + 1, refcheck=False)  # new positions are filled with zeros
            squares[doc_ids] += weights ** 2
        if i % 50_000 == 0:
            print(f"{i:,}/{len(index.df):,} terms")
    if missing:
        print(f"warning: the posting files are missing {missing:,} postings that index.pkl lists")
    doc_ids = np.flatnonzero(squares)
    return doc_ids.astype(np.uint32), np.sqrt(squares[doc_ids]).astype(np.float32)


def main():
    bucket = storage.Client().bucket(se.BUCKET_NAME)
    se._load_body_index()
    index = se.BODY_INDEX
    if update_posting_locs(index, bucket):
        bucket.blob(f"{se.BODY_BASE_DIR}/index.pkl").upload_from_string(pickle.dumps(index))
        print("index.pkl did not match the posting files, uploaded a corrected one")

    doc_ids, norms = doc_norms(
        index,
        lambda f_name: bucket.blob(f"{se.BODY_BASE_DIR}/{f_name}").download_as_bytes(),
        se._get_N_docs(),
    )
    out = io.BytesIO()
    np.savez(out, doc_ids=doc_ids, norms=norms)
    bucket.blob(se.BODY_NORMS_BLOB).upload_from_string(out.getvalue())
    print(f"uploaded the norms of {len(doc_ids):,} articles")


if __name__ == "__main__":
    main()

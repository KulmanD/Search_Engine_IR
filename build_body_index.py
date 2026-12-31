"""
Builds the body index of the whole English Wikipedia with PySpark, on a Dataproc cluster:

    gcloud dataproc jobs submit pyspark build_body_index.py --py-files inverted_index_gcp.py \
        --cluster CLUSTER --region us-central1

Reads the parquet files of the dump from the bucket and writes postings_gcp/ next to them: the
posting files and index.pkl. The cluster needs nltk and google-cloud-storage.
Run prepare_body_index.py afterwards.
"""
import hashlib
import pickle
import re
from collections import defaultdict

import nltk
from google.cloud import storage
from nltk.corpus import stopwords

from inverted_index_gcp import InvertedIndex

BUCKET_NAME = "information-retrival-ex3"
PAGES = f"gs://{BUCKET_NAME}/multistream*_preprocessed.parquet"
NUM_BUCKETS = 124
MIN_DF = 50  # terms in this many articles or fewer are left out

# has to split text exactly like tokenize() in search_frontend.py
RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)

try:
    english_stopwords = frozenset(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    english_stopwords = frozenset(stopwords.words("english"))

corpus_stopwords = {
    "category", "references", "also", "external", "links",
    "may", "first", "see", "history", "people", "one", "two",
    "part", "thumb", "including", "second", "following",
    "many", "however", "would", "became",
}
all_stopwords = english_stopwords.union(corpus_stopwords)


def _hash(s):
    return hashlib.blake2b(bytes(s, encoding="utf8"), digest_size=5).hexdigest()


def token2bucket_id(token):
    return int(_hash(token), 16) % NUM_BUCKETS


def word_count(text, id):
    tokens = [token.group() for token in RE_WORD.finditer(text.lower())]

    tf_dict = {}
    for token in tokens:
        if token in all_stopwords:
            continue
        if token in tf_dict:
            tf_dict[token] += 1
        else:
            tf_dict[token] = 1
    result = []
    for token, freq in tf_dict.items():
        result.append((token, (id, freq)))

    return result


def reduce_word_counts(unsorted_pl):
    return sorted(unsorted_pl, key=lambda x: x[0])


def calculate_df(postings):
    return postings.map(lambda x: (x[0], len(x[1])))


def partition_postings_and_write(postings):
    # (bucket_id, (token, posting_list))
    bucketed = postings.map(lambda x: (token2bucket_id(x[0]), x))

    # (bucket_id, iterable of (token, posting_list))
    grouped = bucketed.groupByKey()

    def write_bucket(bucket):
        bucket_id = bucket[0]
        bucket_items = bucket[1]

        word_postings = []
        for item in bucket_items:
            word_postings.append(item)

        posting_locs = InvertedIndex.write_a_posting_list((bucket_id, word_postings), BUCKET_NAME)
        return posting_locs

    return grouped.map(write_bucket)


def main():
    from pyspark.sql import SparkSession  # only installed on the cluster

    spark = SparkSession.builder.appName("body index").getOrCreate()
    doc_text_pairs = spark.read.parquet(PAGES).select("text", "id").rdd

    word_counts = doc_text_pairs.flatMap(lambda x: word_count(x[0], x[1]))
    postings = word_counts.groupByKey().mapValues(reduce_word_counts)
    postings_filtered = postings.filter(lambda x: len(x[1]) > MIN_DF)
    w2df_dict = calculate_df(postings_filtered).collectAsMap()
    partition_postings_and_write(postings_filtered).collect()

    # index.pkl holds the position of every posting list. The terms can be written in another order
    # on every run, so it must always be replaced together with the posting files.
    bucket = storage.Client().bucket(BUCKET_NAME)
    super_posting_locs = defaultdict(list)
    for blob in bucket.list_blobs(prefix="postings_gcp/"):
        if blob.name.endswith("_posting_locs.pickle"):
            for term, locs in pickle.loads(blob.download_as_bytes()).items():
                super_posting_locs[term].extend(locs)

    inverted = InvertedIndex()
    inverted.posting_locs = super_posting_locs
    inverted.df = w2df_dict
    inverted.write_index(".", "index")
    bucket.blob("postings_gcp/index.pkl").upload_from_filename("index.pkl")
    print(f"indexed {len(w2df_dict):,} terms")


if __name__ == "__main__":
    main()

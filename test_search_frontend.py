"""
Runs the search server against a tiny index held in memory, so no Google Cloud access is needed.

    python -m pytest
"""
import math
import pickle
from collections import Counter

import pytest
from google.cloud import storage
from werkzeug.test import Client

import build_body_index
import inverted_index_gcp
import prepare_body_index
import search_frontend as se
from inverted_index_gcp import InvertedIndex

# article id -> body text. Article 1 is long and mentions "whale" once, article 9 is about whales.
# Ids are chosen so that sorting by id gives the wrong answer.
BODIES = {
    1: "whale " + "harbor ship cargo crane dock " * 30,
    4: "whale harbor ship",
    9: "whale whale whale ocean mammal",
    12: "ocean ship",
    70000: "crane mammal",  # needs more than two bytes, like most real article ids
}
N_DOCS = 1000


class FakeBlob:
    def __init__(self, files, path):
        self.files, self.path, self.name = files, path, path

    def exists(self):
        return self.path in self.files

    def download_as_bytes(self, start=0, end=None):
        # like Cloud Storage, `end` is inclusive and may be past the end of the file
        return self.files[self.path][start:None if end is None else end + 1]

    def upload_from_string(self, data):
        self.files[self.path] = data

    def upload_from_filename(self, name):
        with open(name, "rb") as f:
            self.upload_from_string(f.read())


class FakeClient:
    files = {}

    def bucket(self, _name):
        return self

    def blob(self, path):
        return FakeBlob(self.files, path)

    def list_blobs(self, prefix):
        return [self.blob(path) for path in self.files if path.startswith(prefix)]


class TitleIndex:
    def __init__(self, titles):
        self.postings = {}
        for doc_id, title in titles.items():
            for term in set(se.tokenize(title)):
                self.postings.setdefault(term, []).append((doc_id, 1))
        self.df = {term: len(pl) for term, pl in self.postings.items()}

    def read_a_posting_list(self, _base_dir, term, bucket_name):
        return self.postings[term]


@pytest.fixture
def bucket(monkeypatch, tmp_path):
    """An empty bucket, and a server that has not loaded anything yet."""
    monkeypatch.chdir(tmp_path)  # the index writer leaves its temporary files in the working directory
    monkeypatch.setattr(storage, "Client", FakeClient)
    monkeypatch.setattr(FakeClient, "files", {})
    monkeypatch.setattr(se, "N_DOCS_FALLBACK", N_DOCS)
    monkeypatch.setattr(se, "ID2TITLE", {})
    for name in ("BODY_INDEX", "BODY_NORMS", "TITLE_INDEX", "PAGERANK", "PAGEVIEW", "TERM2BITS"):
        monkeypatch.setattr(se, name, None)
    return FakeClient.files


def run_indexing_job(files, reverse=False):
    """Writes the posting files like the PySpark job does. Returns the index it would save as index.pkl."""
    index = InvertedIndex({doc_id: se.tokenize(text) for doc_id, text in BODIES.items()})
    InvertedIndex.write_a_posting_list((0, sorted(index._posting_list.items(), reverse=reverse)), se.BUCKET_NAME)
    index.posting_locs = pickle.loads(files["postings_gcp/0_posting_locs.pickle"])
    return index


@pytest.fixture
def body_index(bucket):
    bucket["postings_gcp/index.pkl"] = pickle.dumps(run_indexing_job(bucket))


def ids(path, **query):
    # not app.test_client(): the one in Flask 2.0.2 does not work with the Werkzeug version on the VM
    response = Client(se.app).get(path, query_string=query)
    assert response.status_code == 200
    return [doc_id for doc_id, _title in response.get_json()]


def cosine(query, text):
    """Cosine similarity worked out from the full texts, without using an index."""
    df = Counter(t for body in BODIES.values() for t in set(se.tokenize(body)))
    idf = {t: math.log10(N_DOCS / n) for t, n in df.items()}
    q = {t: tf / len(se.tokenize(query)) * idf[t] for t, tf in Counter(se.tokenize(query)).items() if t in idf}
    d = {t: (1 + math.log10(tf)) * idf[t] for t, tf in Counter(se.tokenize(text)).items()}
    dot = sum(w * d.get(t, 0.0) for t, w in q.items())
    return dot / math.hypot(*q.values()) / math.hypot(*d.values())


@pytest.mark.parametrize("block_size", [18, 1999998])  # 18 bytes is 3 postings, so lists span several files
def test_posting_lists_survive_being_written_and_read(bucket, monkeypatch, block_size):
    monkeypatch.setattr(inverted_index_gcp, "BLOCK_SIZE", block_size)
    postings = {"whale": [(70000 + i, i) for i in range(1, 9)], "ocean": [(5, 2)], "ship": [(6, 1), (7, 65535)]}
    InvertedIndex.write_a_posting_list((0, list(postings.items())), se.BUCKET_NAME)

    index = InvertedIndex()
    index.df = {term: len(pl) for term, pl in postings.items()}
    index.posting_locs = pickle.loads(bucket["postings_gcp/0_posting_locs.pickle"])
    for term, pl in postings.items():
        assert index.read_a_posting_list("postings_gcp", term, se.BUCKET_NAME) == pl


@pytest.mark.parametrize("query", ["whale", "ship", "ocean whale", "ship ship crane mammal", "whale unknownword"])
def test_body_search_ranks_by_cosine_similarity(body_index, query):
    prepare_body_index.main()
    expected = {doc_id: cosine(query, text) for doc_id, text in BODIES.items()}
    expected = {doc_id: score for doc_id, score in expected.items() if score > 0}
    assert ids("/search_body", query=query) == sorted(expected, key=lambda d: (-expected[d], d))
    assert se._body_scores(se.tokenize(query)) == pytest.approx(expected)


def test_norms_are_the_same_when_posting_lists_span_files(bucket, monkeypatch):
    norms = []
    for block_size in (18, 1999998):
        monkeypatch.setattr(inverted_index_gcp, "BLOCK_SIZE", block_size)
        index = run_indexing_job(bucket)
        norms.append(prepare_body_index.doc_norms(index, lambda f: bucket[f"postings_gcp/{f}"], N_DOCS))
    assert norms[0][0].tolist() == norms[1][0].tolist() == sorted(BODIES)
    assert norms[0][1].tolist() == pytest.approx(norms[1][1].tolist())


def test_index_file_from_another_run_is_repaired(body_index, bucket, monkeypatch):
    old_index = pickle.loads(bucket["postings_gcp/index.pkl"])
    run_indexing_job(bucket, reverse=True)  # writes the terms in another order and leaves index.pkl as it is
    with pytest.raises(SystemExit, match="does not match"):
        prepare_body_index.doc_norms(old_index, lambda f: bucket[f"postings_gcp/{f}"], N_DOCS)

    prepare_body_index.main()
    monkeypatch.setattr(se, "BODY_INDEX", None)  # the server reads index.pkl again after a restart
    assert ids("/search_body", query="whale") == [9, 4, 1]


# without the norms file the server falls back to plain TF-IDF
def test_one_word_query_is_ranked_by_relevance_not_by_id(body_index):
    assert ids("/search_body", query="whale")[0] == 9


def test_combined_search_uses_the_same_body_ranking(body_index, monkeypatch):
    monkeypatch.setattr(se, "USE_COMBINED_SEARCH", True)
    monkeypatch.setattr(se, "TITLE_INDEX", TitleIndex({}))
    assert ids("/search", query="whale")[0] == 9


def test_default_search_ranks_by_title_matches_then_pagerank_then_page_views(bucket, monkeypatch):
    titles = {1: "Whale", 2: "Whale", 3: "Whale", 4: "Whale", 5: "Ocean Whale", 6: "Ocean"}
    monkeypatch.setattr(se, "TITLE_INDEX", TitleIndex(titles))
    monkeypatch.setattr(se, "ID2TITLE", titles)
    monkeypatch.setattr(se, "PAGERANK", {1: 0.5, 2: 9.0, 3: 0.5, 4: 0.5, 5: 0.1, 6: 0.2})
    monkeypatch.setattr(se, "PAGEVIEW", {1: 10, 2: 0, 3: 900, 4: 10, 5: 0, 6: 0})
    assert ids("/search", query="ocean whale") == [5, 2, 3, 1, 4, 6]


def test_anchor_search_loads_its_routing_table(bucket, monkeypatch):
    bucket[se.TERM2PARTS_BLOB] = pickle.dumps({"whale": 0b101})  # the term is in parts 0 and 2
    monkeypatch.setattr(se, "ENABLE_ANCHOR", True)
    monkeypatch.setattr(se, "_anchor_fetch_posting", lambda part_id, _term: {0: [(7, 1)], 2: [(3, 1), (7, 4)]}[part_id])
    assert ids("/search_anchor", query="whale") == [7, 3]


def test_articles_and_queries_are_split_into_the_same_words():
    text = "The Category: rock'n'roll and e-mail, #tag @user naïve WHALES whales 1666 U.S. two"
    counts = {term: tf for term, (_doc_id, tf) in build_body_index.word_count(text, 7)}
    assert counts == Counter(se.tokenize(text))
    assert counts["whales"] == 2

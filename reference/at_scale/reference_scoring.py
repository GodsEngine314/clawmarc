"""S3 reference scoring implementation.

This is a study-specific reference scorer, not a modification
of original Clawmarc source.
"""

import math
import re
import unicodedata
from collections import Counter, defaultdict


def tokens(text):
    if not isinstance(text, str):
        raise TypeError("Expected string")
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"\w+", text, flags=re.UNICODE)


class BM25Index:
    """Okapi BM25, positive RSJ IDF, k1=1.2, b=0.75."""

    def __init__(self, documents, k1=1.2, b=0.75):
        if not documents:
            raise ValueError("Empty candidate pool")

        self.k1 = float(k1)
        self.b = float(b)
        self.term_freq = {}
        self.doc_lengths = {}
        df = Counter()

        for doc_id in sorted(documents):
            text = documents[doc_id]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Missing searchable text: " + doc_id)

            words = tokens(text)
            if not words:
                raise ValueError("Zero-token document: " + doc_id)

            tf = Counter(words)
            self.term_freq[doc_id] = tf
            self.doc_lengths[doc_id] = len(words)
            df.update(tf.keys())

        n = len(self.term_freq)
        self.avgdl = math.fsum(
            self.doc_lengths.values()
        ) / n

        self.idf = {
            term: math.log1p(
                (n - count + 0.5) / (count + 0.5)
            )
            for term, count in df.items()
        }

    def scores(self, query_text):
        query_terms = list(dict.fromkeys(tokens(query_text)))
        results = {}

        for doc_id in sorted(self.term_freq):
            tf = self.term_freq[doc_id]
            dl = self.doc_lengths[doc_id]

            norm = self.k1 * (
                1 - self.b + self.b * dl / self.avgdl
            )

            contributions = []

            for term in query_terms:
                freq = tf.get(term, 0)
                if freq:
                    contributions.append(
                        self.idf[term]
                        * freq * (self.k1 + 1)
                        / (freq + norm)
                    )

            results[doc_id] = math.fsum(contributions)

        return results


def cosine(a, b):
    a = [float(x) for x in a]
    b = [float(x) for x in b]

    if not a or len(a) != len(b):
        raise ValueError("Invalid vector dimensions")

    na = math.sqrt(math.fsum(x * x for x in a))
    nb = math.sqrt(math.fsum(x * x for x in b))

    if na == 0 or nb == 0:
        raise ValueError("Zero vector")

    value = math.fsum(
        x * y for x, y in zip(a, b)
    ) / (na * nb)

    return max(-1.0, min(1.0, value))


def rank_pdfs(scores):
    if not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("Invalid score")

    return sorted(
        scores,
        key=lambda doc: (-scores[doc], doc)
    )


def rank_families(scores, family_by_doc):
    if set(scores) != set(family_by_doc):
        raise ValueError("Candidate mismatch")

    if not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("Invalid score")

    best = {}

    for doc_id in sorted(scores):
        family = family_by_doc[doc_id]
        score = scores[doc_id]

        if (
            family not in best
            or score > best[family][0]
            or (
                score == best[family][0]
                and doc_id < best[family][1]
            )
        ):
            best[family] = (score, doc_id)

    return sorted(
        best,
        key=lambda family: (
            -best[family][0],
            family,
            best[family][1]
        )
    )


def family_metrics(ranking, relevant_family):
    if relevant_family not in ranking:
        raise ValueError("No eligible relevant family")

    rank = ranking.index(relevant_family) + 1

    return {
        "ndcg_at_10":
            1 / math.log2(rank + 1)
            if rank <= 10 else 0.0,
        "mrr_at_10":
            1 / rank if rank <= 10 else 0.0,
        "recall_at_100":
            1.0 if rank <= 100 else 0.0,
        "hit_at_1":
            1.0 if rank == 1 else 0.0,
        "top_5":
            1.0 if rank <= 5 else 0.0,
        "average_precision":
            1 / rank,
    }


def pdf_ndcg_at_10(ranking, relevant_docs):
    relevant = set(relevant_docs)

    if not relevant or not relevant.intersection(ranking):
        raise ValueError("No eligible positive PDF")

    dcg = math.fsum(
        1 / math.log2(rank + 1)
        for rank, doc in enumerate(ranking[:10], 1)
        if doc in relevant
    )

    ideal = math.fsum(
        1 / math.log2(rank + 1)
        for rank in range(
            1, min(len(relevant), 10) + 1
        )
    )

    return dcg / ideal


def equal_family_macro(pairs):
    grouped = defaultdict(list)

    for family, score in pairs:
        if not math.isfinite(score):
            raise ValueError("Invalid metric")
        grouped[family].append(score)

    if not grouped:
        raise ValueError("No eligible families")

    return math.fsum(
        math.fsum(values) / len(values)
        for _, values in sorted(grouped.items())
    ) / len(grouped)

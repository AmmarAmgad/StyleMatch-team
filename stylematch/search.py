"""Combine the four similarities (colour, HOG, edges, SIFT words) into one score."""
import numpy as np

from stylematch.color import histogram_intersection
from stylematch.retrieval import cross_variant_recall_at_k, rank_gallery, recall_at_k

FEATURES = ("color", "hog", "edges", "bovw")


def similarities(q, g, index):
    """The four similarity matrices (queries x gallery). `index` is the inverted index of g."""
    return {"color": histogram_intersection(q["color"], g["color"]), "hog": q["hog"] @ g["hog"].T,
            "edges": q["edges"] @ g["edges"].T, "bovw": index.search(q["bovw"])}


def ids(records):
    return [r["item_id"] for r in records], [r["variant"] for r in records]


def both_recalls(similarity, queries, gallery, ks=(1, 5, 10, 20)):
    """Standard and cross-variant Recall@K, and the number of cross-variant queries."""
    (q, qv), (g, gv) = ids(queries), ids(gallery)
    cross, used = cross_variant_recall_at_k(similarity, q, qv, g, gv, ks)
    return recall_at_k(rank_gallery(similarity), q, g, ks), cross, used


def objective(similarity, queries, gallery):
    """What every choice on the tuning set maximises."""
    standard, cross, _ = both_recalls(similarity, queries, gallery, (1, 10))
    return (standard[1] + cross[10]) / 2, standard[1], cross[10]


def combine(similarities, scaling, weights):
    """Weighted sum. Each similarity is first shifted and scaled to mean 0 and spread 1.

    The mean and spread come from the tuning set, so one search needs no other queries.
    """
    return sum(weights[f] * (similarities[f] - scaling[f][0]) / scaling[f][1] for f in FEATURES if weights[f])


def make_shortlist(scores, word_scores, size, join):
    """Photos to verify for one query: the best by the combination, or half from it and half by SIFT words."""
    best = np.argsort(-scores, kind="stable")
    if not join:
        return best[:size]
    by_words = np.argsort(-word_scores, kind="stable")
    return np.unique(np.concatenate([best[:size // 2], by_words[:size // 2]]))


def rerank(scores, shortlist, inliers, weight):
    """New scores for one query: the shortlist goes first, ordered by score + weight * log(1 + inliers).

    The logarithm makes the first few agreeing points count more than the hundredth.
    """
    new = scores - (scores.max() - scores.min() + 1000)  # everything else stays behind, in its old order
    new[shortlist] = scores[shortlist] + weight * np.log1p(inliers)
    return new

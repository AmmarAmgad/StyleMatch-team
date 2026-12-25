"""Ranking and Recall@K. An image is correct when its item_id matches the query's."""
import numpy as np


def rank_gallery(similarity):
    """For each query (row), gallery indices from most to least similar."""
    return np.argsort(-np.asarray(similarity), axis=1, kind="stable")


def recall_at_k(ranking, query_ids, gallery_ids, ks=(1, 5, 10, 20)):
    """Share of queries with at least one image of the same item_id in the top K."""
    query_ids, gallery_ids = np.asarray(query_ids), np.asarray(gallery_ids)
    correct = gallery_ids[ranking] == query_ids[:, None]
    return {k: float(correct[:, :k].any(axis=1).mean()) for k in ks}


def cross_variant_recall_at_k(similarity, query_ids, query_variants, gallery_ids, gallery_variants,
                              ks=(1, 5, 10, 20)):
    """Recall@K when photos of the query's own colour variant do not count.

    For each query, gallery images with the same item_id AND the same variant are
    ignored. Queries with no other correct image are left out.
    Returns the recall and the number of queries used.
    """
    query_ids, gallery_ids = np.asarray(query_ids), np.asarray(gallery_ids)
    query_variants, gallery_variants = np.asarray(query_variants), np.asarray(gallery_variants)
    same_item = query_ids[:, None] == gallery_ids
    same_variant = query_variants[:, None] == gallery_variants
    ignored = same_item & same_variant
    correct = same_item & ~same_variant

    ranking = rank_gallery(np.where(ignored, -np.inf, similarity))  # ignored images go last
    used = correct.any(axis=1)
    hits = np.take_along_axis(correct, ranking, axis=1)[used]
    return {k: float(hits[:, :k].any(axis=1).mean()) for k in ks}, int(used.sum())

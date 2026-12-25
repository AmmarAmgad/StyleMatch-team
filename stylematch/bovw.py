"""Bag of visual words: a photo is described by how often each "visual word" occurs in it."""
import numpy as np
from scipy.sparse import csr_matrix, vstack
from sklearn.cluster import MiniBatchKMeans


def train_words(descriptors, size):
    """k-means: the centres of `size` groups of similar SIFT descriptors are the visual words.

    64-bit input is 3 to 4 times faster here: with 32-bit input scikit-learn converts
    all the data again for every starting centre it picks.
    """
    kmeans = MiniBatchKMeans(size, batch_size=10000, n_init=1, max_iter=30, random_state=0)
    return kmeans.fit(descriptors.astype(np.float64)).cluster_centers_.astype(np.float32)


def nearest_words(descriptors, words):
    """For each descriptor, the number of the closest visual word."""
    if not len(descriptors):
        return np.zeros(0, int)
    # |d - w|^2 = |d|^2 - 2 d.w + |w|^2, and |d|^2 is the same for every word.
    distance = (words ** 2).sum(axis=1) - 2 * descriptors.astype(np.float32) @ words.T
    return distance.argmin(axis=1)


def word_counts(descriptors, words):
    """One sparse row: how often each word occurs. No keypoints gives an empty row."""
    numbers, counts = np.unique(nearest_words(descriptors, words), return_counts=True)
    return csr_matrix((counts.astype(np.float32), (np.zeros(len(numbers), int), numbers)), shape=(1, len(words)))


def inverse_document_frequency(counts):
    """Words found in few photos say more than words found everywhere."""
    photos_with_word = np.ravel((counts > 0).sum(axis=0))
    return np.log((1 + counts.shape[0]) / (1 + photos_with_word)).astype(np.float32)


def tf_idf(counts, idf):
    """Weight the counts and scale every row to length 1. Empty rows stay empty."""
    weighted = csr_matrix(counts.multiply(idf))
    length = np.sqrt(np.ravel(weighted.multiply(weighted).sum(axis=1)))
    length[length == 0] = 1
    return csr_matrix(weighted.multiply(1 / length[:, None]))


class InvertedIndex:
    """For each visual word, the photos that contain it (a sparse matrix, words x photos).

    A search only touches the lists of the words in the query, so it is fast.
    """

    def __init__(self, vectors):
        self.photos_of_word = vectors.T.tocsr()

    def search(self, query_vectors):
        """Cosine similarity of every query (row) with every photo (column)."""
        return (query_vectors @ self.photos_of_word).toarray()


def stack(rows):
    return vstack(rows).tocsr()

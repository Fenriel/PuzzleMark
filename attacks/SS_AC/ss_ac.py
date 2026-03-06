import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import FastICA


def cal_spectral_signatures(code_repr, poison_ratio):
    mean_vec = np.mean(code_repr, axis=0)
    matrix = code_repr - mean_vec
    u, sv, v = np.linalg.svd(matrix, full_matrices=False)
    eigs = v[:1]
    corrs = np.matmul(eigs, np.transpose(matrix))
    scores = np.linalg.norm(corrs, axis=0)
    index = np.argsort(scores)
    good = index[:-int(len(index) * 1.5 * (poison_ratio / (1 + poison_ratio)))]
    bad = index[-int(len(index) * 1.5 * (poison_ratio / (1 + poison_ratio))):]
    return good, bad


def cal_activations(code_repr):
    clusterer = MiniBatchKMeans(n_clusters=2, n_init=100, random_state=42)
    projector = FastICA(n_components=32, max_iter=1000, tol=0.005, random_state=42)
    reduced_activations = projector.fit_transform(code_repr)
    clusters = clusterer.fit_predict(reduced_activations)
    sizes = np.bincount(clusters)
    poison_clusters = [int(np.argmin(sizes))]
    clean_clusters = list(set(clusters) - set(poison_clusters))
    assigned_clean = np.empty(np.shape(clusters))
    assigned_clean[np.isin(clusters, clean_clusters)] = 1
    assigned_clean[np.isin(clusters, poison_clusters)] = 0
    good = np.where(assigned_clean == 1)
    bad = np.where(assigned_clean == 0)
    return good[0], bad[0]

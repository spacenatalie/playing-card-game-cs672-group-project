
import numpy as np
from sklearn.cluster import DBSCAN
from scipy.spatial.distance import cdist


def estimate_epsilon(
    coords,
    factor=1.5,
    quantile=0.5,
    min_eps=0.03,
    max_eps=0.35,
):
    """
    Estimate a clustering radius from the spatial
    distribution of detected cards.
    """
    if len(coords) < 2:
        return min_eps

    distances = cdist(coords, coords)

    # Exclude each card's distance to itself.
    np.fill_diagonal(distances, np.inf)

    # Find the closest neighbor of each card.
    nearest = np.min(distances, axis=1)

    # Estimate typical card spacing.
    spacing = np.quantile(nearest, quantile)

    # Derive and constrain the clustering radius.
    eps = spacing * factor

    return float(np.clip(eps, min_eps, max_eps))


def cluster_cards_adaptive(
    predictions,
    image_width,
    image_height,
    factor=1.5,
    quantile=0.5,
):
    """
    Group detected cards using an adaptive DBSCAN radius.

    Returns one cluster ID per prediction, preserving
    the original prediction order.
    """
    if not predictions:
        return []

    if len(predictions) == 1:
        return [0]

    coords = np.array([
        [p.x / image_width, p.y / image_height]
        for p in predictions
    ])

    eps = estimate_epsilon(
        coords,
        factor=factor,
        quantile=quantile,
    )

    labels = DBSCAN(
        eps=eps,
        min_samples=1,
    ).fit_predict(coords)

    return labels.tolist()


def cluster_cards_hierarchical(
    predictions,
    image_width,
    image_height,
    factor=1.5,
    quantile=0.75,
    linkage="complete",
):
    from sklearn.cluster import AgglomerativeClustering

    if not predictions:
        return []

    if len(predictions) == 1:
        return [0]

    coords = np.array([
        [p.x / image_width, p.y / image_height]
        for p in predictions
    ])

    threshold = estimate_epsilon(
        coords,
        factor=factor,
        quantile=quantile,
    )

    model = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=threshold,
        linkage=linkage,
    )

    return model.fit_predict(coords).tolist()

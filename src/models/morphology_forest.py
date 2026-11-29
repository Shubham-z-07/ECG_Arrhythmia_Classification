"""Random Forest using cross-validated, class-conditional ECG template distances."""

import numpy as np
from scipy.spatial import cKDTree
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted, validate_data


class MorphologyRandomForestClassifier(ClassifierMixin, BaseEstimator):
    """Add class-relative template distances to a standard Random Forest.

    For each training row, remove that row from any neighbor results. Every
    external row is compared only against the fitted training-fold index.
    """

    def __init__(
        self,
        template_columns: tuple[int, ...],
        n_estimators: int = 150,
        n_neighbors: int = 5,
        max_features: str | float = "sqrt",
        min_samples_leaf: int = 1,
        class_weight: str | None = None,
        max_samples: float | None = None,
        n_jobs: int = 1,
        random_state: int | None = None,
    ) -> None:
        self.template_columns = template_columns
        self.n_estimators = n_estimators
        self.n_neighbors = n_neighbors
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.class_weight = class_weight
        self.max_samples = max_samples
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _coordinates(self, x: np.ndarray) -> np.ndarray:
        # Earlier samples are denser to preserve steep morphology near the beat start.
        return x[:, self.template_columns]

    def _template_features(
        self, coordinates: np.ndarray, fit_labels: np.ndarray | None = None
    ) -> np.ndarray:
        features = []
        nearest_distances = []
        neighbors = self.n_neighbors
        for label, index in zip(self.classes_, self.template_indices_):
            distances, indices = index.query(
                coordinates, k=neighbors + 1, eps=0.15, workers=self.n_jobs
            )
            if fit_labels is not None:
                # Within a class index, reference rows retain their training order.
                own_rows = np.flatnonzero(fit_labels == label)
                is_self = indices[own_rows] == np.arange(len(own_rows))[:, None]
                distances[own_rows] = np.sort(np.where(is_self, np.inf, distances[own_rows]), axis=1)
            nearest = distances[:, 0]
            nearest_distances.append(nearest)
            features.extend((nearest, distances[:, :neighbors].mean(axis=1)))

        nearest = np.column_stack(nearest_distances)
        best = nearest.min(axis=1, keepdims=True)
        # Ratios measure ambiguity independent of the absolute template distance.
        ratios = (nearest + 1e-3) / (best + 1e-3)
        return np.column_stack([*features, ratios]).astype(np.float32)

    def fit(self, x: np.ndarray, y: np.ndarray):
        x, y = validate_data(self, x, y, dtype=np.float32, reset=True)
        classes, counts = np.unique(y, return_counts=True)
        if self.n_neighbors < 1 or counts.min() <= self.n_neighbors:
            raise ValueError("Each class needs at least n_neighbors + 1 reference beats.")
        if len(classes) < 2 or not self.template_columns:
            raise ValueError("Template matching requires two classes and valid template columns.")
        if min(self.template_columns) < 0 or max(self.template_columns) >= x.shape[1]:
            raise ValueError("Template column indices are outside the feature matrix.")

        self.classes_ = classes
        coordinates = self._coordinates(x)
        self.template_indices_ = tuple(cKDTree(coordinates[y == label]) for label in classes)
        template_features = self._template_features(coordinates, fit_labels=y)
        self.forest_ = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_features=self.max_features,
            min_samples_leaf=self.min_samples_leaf,
            class_weight=self.class_weight,
            max_samples=self.max_samples,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        self.forest_.fit(np.column_stack((x, template_features)), y)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "forest_")
        x = validate_data(self, x, dtype=np.float32, reset=False)
        template_features = self._template_features(self._coordinates(x))
        return self.forest_.predict_proba(np.column_stack((x, template_features)))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(x).argmax(axis=1)]

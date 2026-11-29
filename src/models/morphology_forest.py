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
    With patient groups, training queries exclude all references from their patient.
    """

    def __init__(
        self,
        template_columns: tuple[int, ...],
        search_columns: tuple[int, ...] = (),
        n_estimators: int = 150,
        n_neighbors: int = 5,
        criterion: str = "gini",
        max_features: str | float = "sqrt",
        min_samples_leaf: int = 1,
        class_weight: str | None = None,
        max_samples: float | None = None,
        n_jobs: int = 1,
        random_state: int | None = None,
        drop_columns: tuple[int, ...] = (),
    ) -> None:
        self.template_columns = template_columns
        self.search_columns = search_columns
        self.n_estimators = n_estimators
        self.n_neighbors = n_neighbors
        self.criterion = criterion
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.class_weight = class_weight
        self.max_samples = max_samples
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.drop_columns = drop_columns

    def _coordinates(self, x: np.ndarray) -> np.ndarray:
        if not self.search_columns:
            return x[:, self.template_columns]
        coordinates = x[:, self.search_columns].copy()
        # The final coordinate measures a duration in seconds.
        coordinates[:, -1] *= 2.5
        return coordinates

    def _template_features(
        self,
        coordinates: np.ndarray,
        waveforms: np.ndarray | None = None,
        fit_labels: np.ndarray | None = None,
    ) -> np.ndarray:
        features = []
        nearest_distances = []
        waveform_features = []
        neighbors = self.n_neighbors
        candidate_count = neighbors + (4 if waveforms is not None else 0)
        for class_index, (label, index) in enumerate(zip(self.classes_, self.template_indices_)):
            positions = list(range(1, min(index.n, candidate_count + 1) + 1))
            distances, indices = index.query(coordinates, k=positions, eps=0.15, workers=self.n_jobs)
            is_self = np.zeros(indices.shape, dtype=bool)
            if fit_labels is not None:
                # Within a class index, reference rows retain their training order.
                own_rows = np.flatnonzero(fit_labels == label)
                is_self[own_rows] = indices[own_rows] == np.arange(len(own_rows))[:, None]
                distances[own_rows] = np.sort(np.where(is_self[own_rows], np.inf, distances[own_rows]), axis=1)
            nearest = distances[:, 0]
            nearest_distances.append(nearest)
            features.extend((nearest, distances[:, :neighbors].mean(axis=1)))

            if waveforms is not None:
                waveform_features.extend(
                    self._waveform_distances(
                        waveforms, self.template_waveforms_[class_index], indices, is_self
                    )
                )

        nearest = np.column_stack(nearest_distances)
        best = nearest.min(axis=1, keepdims=True)
        # Ratios measure ambiguity independent of the absolute template distance.
        ratios = (nearest + 1e-3) / (best + 1e-3)
        return np.column_stack([*features, ratios, *waveform_features]).astype(np.float32)

    @staticmethod
    def _waveform_distances(
        waveforms: np.ndarray,
        references: np.ndarray,
        indices: np.ndarray,
        is_self: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        closest = np.empty(len(waveforms))
        mean_nearest = np.empty(len(waveforms))
        for start in range(0, len(waveforms), 2048):
            rows = slice(start, start + 2048)
            difference = references[indices[rows]] - waveforms[rows, None]
            distance = np.sqrt(np.sum(difference**2, axis=-1))
            distance[is_self[rows]] = np.inf
            closest[rows] = distance.min(axis=1)
            retained = min(3, distance.shape[1])
            mean_nearest[rows] = np.partition(distance, retained - 1, axis=1)[:, :retained].mean(axis=1)
        return closest, mean_nearest

    def _build_index(
        self, coordinates: np.ndarray, labels: np.ndarray, waveforms: np.ndarray | None
    ) -> None:
        self.template_indices_ = tuple(cKDTree(coordinates[labels == label]) for label in self.classes_)
        if waveforms is not None:
            self.template_waveforms_ = tuple(waveforms[labels == label] for label in self.classes_)

    def _forest_inputs(self, x: np.ndarray, distances: np.ndarray) -> np.ndarray:
        dropped = getattr(self, "drop_columns", ())
        if dropped:
            x = np.delete(x, dropped, axis=1)
        return np.column_stack((x, distances))

    def fit(self, x: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None):
        x, y = validate_data(self, x, y, dtype=np.float32, reset=True)
        classes, counts = np.unique(y, return_counts=True)
        candidate_count = self.n_neighbors + (4 if self.search_columns else 0)
        if self.n_neighbors < 1 or (groups is None and counts.min() <= candidate_count):
            raise ValueError("Each class needs more reference beats than the requested neighbor count.")
        if len(classes) < 2 or not self.template_columns:
            raise ValueError("Template matching requires two classes and valid template columns.")
        columns = (*self.template_columns, *self.search_columns)
        if min(columns) < 0 or max(columns) >= x.shape[1]:
            raise ValueError("Template column indices are outside the feature matrix.")

        self.classes_ = classes
        self.class_score_weights_ = np.ones(len(classes), dtype=np.float64)
        coordinates = self._coordinates(x)
        waveforms = x[:, self.template_columns] if self.search_columns else None
        if groups is None:
            self._build_index(coordinates, y, waveforms)
            template_features = self._template_features(coordinates, waveforms, fit_labels=y)
        else:
            groups = np.asarray(groups)
            if groups.shape != y.shape:
                raise ValueError("Each training beat must have one patient ID.")
            width = len(classes) * (5 if waveforms is not None else 3)
            template_features = np.empty((len(y), width), dtype=np.float32)
            for patient in np.unique(groups):
                query = groups == patient
                reference = ~query
                remaining = [np.count_nonzero(y[reference] == label) for label in classes]
                if min(remaining) == 0:
                    raise ValueError("Each class needs template references from a different patient.")
                reference_waveforms = None if waveforms is None else waveforms[reference]
                query_waveforms = None if waveforms is None else waveforms[query]
                self._build_index(coordinates[reference], y[reference], reference_waveforms)
                template_features[query] = self._template_features(coordinates[query], query_waveforms)
            self._build_index(coordinates, y, waveforms)
        self.forest_ = RandomForestClassifier(
            n_estimators=self.n_estimators,
            criterion=self.criterion,
            max_features=self.max_features,
            min_samples_leaf=self.min_samples_leaf,
            class_weight=self.class_weight,
            max_samples=self.max_samples,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        self.forest_.fit(self._forest_inputs(x, template_features), y)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "forest_")
        x = validate_data(self, x, dtype=np.float32, reset=False)
        waveforms = x[:, self.template_columns] if self.search_columns else None
        template_features = self._template_features(self._coordinates(x), waveforms)
        probabilities = self.forest_.predict_proba(self._forest_inputs(x, template_features))
        weighted = probabilities * self.class_score_weights_
        return weighted / weighted.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(x).argmax(axis=1)]

"""Random Forest using cross-validated, class-conditional ECG template distances."""

import numpy as np
from scipy.spatial import cKDTree
from sklearn.base import BaseEstimator, ClassifierMixin, clone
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
        hard_example_strength: float = 0.0,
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
        self.hard_example_strength = hard_example_strength

    def __setstate__(self, state: dict) -> None:
        state.setdefault("hard_example_strength", 0.0)
        state.setdefault("focused_forest_", None)
        super().__setstate__(state)

    def _coordinates(self, x: np.ndarray) -> np.ndarray:
        if not self.search_columns:
            return x[:, self.template_columns]
        coordinates = x[:, self.search_columns].copy()
        # The final coordinate is the observed duration in seconds.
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
            distances, indices = index.query(
                coordinates, k=candidate_count + 1, eps=0.15, workers=self.n_jobs
            )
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
            mean_nearest[rows] = np.partition(distance, 2, axis=1)[:, :3].mean(axis=1)
        return closest, mean_nearest

    def fit(self, x: np.ndarray, y: np.ndarray):
        x, y = validate_data(self, x, y, dtype=np.float32, reset=True)
        classes, counts = np.unique(y, return_counts=True)
        candidate_count = self.n_neighbors + (4 if self.search_columns else 0)
        if self.n_neighbors < 1 or counts.min() <= candidate_count:
            raise ValueError("Each class needs more reference beats than the requested neighbor count.")
        if len(classes) < 2 or not self.template_columns:
            raise ValueError("Template matching requires two classes and valid template columns.")
        columns = (*self.template_columns, *self.search_columns)
        if min(columns) < 0 or max(columns) >= x.shape[1]:
            raise ValueError("Template column indices are outside the feature matrix.")
        if not np.isfinite(self.hard_example_strength) or self.hard_example_strength < 0:
            raise ValueError("Hard-example strength must be finite and nonnegative.")
        use_focused_trees = self.hard_example_strength > 0
        if use_focused_trees and self.n_estimators < 2:
            raise ValueError("Hard-example weighting requires at least two trees.")

        self.classes_ = classes
        self.class_score_weights_ = np.ones(len(classes), dtype=np.float64)
        coordinates = self._coordinates(x)
        waveforms = x[:, self.template_columns] if self.search_columns else None
        self.template_indices_ = tuple(cKDTree(coordinates[y == label]) for label in classes)
        if waveforms is not None:
            self.template_waveforms_ = tuple(waveforms[y == label] for label in classes)
        template_features = self._template_features(coordinates, waveforms, fit_labels=y)
        features = np.column_stack((x, template_features))
        initial_trees = self.n_estimators // 2 if use_focused_trees else self.n_estimators
        self.forest_ = RandomForestClassifier(
            n_estimators=initial_trees,
            criterion=self.criterion,
            max_features=self.max_features,
            min_samples_leaf=self.min_samples_leaf,
            class_weight=self.class_weight,
            max_samples=self.max_samples,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            oob_score=use_focused_trees,
        ).fit(features, y)
        self.focused_forest_ = None
        if use_focused_trees:
            # The first set of trees estimates difficulty using rows outside each bootstrap draw.
            class_columns = np.searchsorted(self.classes_, y)
            oob_scores = self.forest_.oob_decision_function_
            confidence = oob_scores[np.arange(len(y)), class_columns]
            difficulty = np.where(oob_scores.sum(axis=1) > 0, 1 - confidence, 0)
            strengths = np.where(np.isin(y, (1, 3)), self.hard_example_strength, self.hard_example_strength * 0.4)
            weights = 1 + strengths * difficulty ** 2
            next_seed = None if self.random_state is None else (self.random_state + 1) % (2 ** 32)
            self.focused_forest_ = clone(self.forest_).set_params(
                n_estimators=self.n_estimators - initial_trees, random_state=next_seed, oob_score=False,
            ).fit(features, y, sample_weight=weights)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "forest_")
        x = validate_data(self, x, dtype=np.float32, reset=False)
        waveforms = x[:, self.template_columns] if self.search_columns else None
        template_features = self._template_features(self._coordinates(x), waveforms)
        features = np.column_stack((x, template_features))
        probabilities = self.forest_.predict_proba(features)
        if self.focused_forest_ is not None:
            focused = self.focused_forest_.predict_proba(features)
            fraction = self.focused_forest_.n_estimators / self.n_estimators
            probabilities = probabilities * (1 - fraction) + focused * fraction
        weighted = probabilities * self.class_score_weights_
        return weighted / weighted.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(x).argmax(axis=1)]

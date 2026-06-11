import numpy as np
from typing import List, Tuple, Optional
from collections import Counter, deque
import logging
from config.default_params import DEFAULT_GB_PURITY, DEFAULT_GB_MAX_CLUSTERS, DEFAULT_GB_MULTI_LABEL_VOTE_ENABLE, DEFAULT_GB_MULTI_LABEL_VOTE_GAMMA, DEFAULT_SEED
logger = logging.getLogger(__name__)

class GranularBall:

    def __init__(self, center: np.ndarray, samples: List[np.ndarray], sample_indices: List[int], labels: List[int], purity: float, corrected_label: int, per_label_ratio: Optional[List[float]]=None):
        self.center = center
        self.samples = samples
        self.sample_indices = sample_indices
        self.labels = labels
        self.purity = purity
        self.corrected_label = corrected_label
        self.per_label_ratio = per_label_ratio
        self.radius = self._calculate_radius()

    def _calculate_radius(self) -> float:
        if not self.samples:
            return 0.0
        distances = [np.linalg.norm(sample - self.center) for sample in self.samples]
        return np.mean(distances) if distances else 0.0

class GranularBallBuilder:

    def __init__(self, purity_threshold: float=DEFAULT_GB_PURITY, max_clusters: int=DEFAULT_GB_MAX_CLUSTERS, enable_multi_label_vote: bool=DEFAULT_GB_MULTI_LABEL_VOTE_ENABLE, multi_label_vote_gamma: float=DEFAULT_GB_MULTI_LABEL_VOTE_GAMMA, random_state: int=DEFAULT_SEED):
        self.purity_threshold = purity_threshold
        self.max_clusters = max_clusters
        self.random_state = int(random_state)
        self.enable_multi_label_vote = bool(enable_multi_label_vote)
        try:
            self.multi_label_vote_gamma = float(multi_label_vote_gamma)
        except Exception:
            self.multi_label_vote_gamma = 0.5
        self.multi_label_vote_gamma = max(0.0, min(1.0, self.multi_label_vote_gamma))

    def _count_category_combinations(self, labels) -> int:
        if not isinstance(labels, (list, np.ndarray)) or len(labels) == 0:
            return 1
        unique_combos = set()
        for label in labels:
            if isinstance(label, (list, np.ndarray)):
                unique_combos.add(tuple(int(x) for x in label))
            else:
                unique_combos.add((int(label),))
        return max(1, len(unique_combos))

    def _split_cluster_count(self, labels, n_samples: int) -> int:
        return max(2, min(self._count_category_combinations(labels), n_samples, self.max_clusters))

    def calculate_purity(self, labels: List) -> Tuple[float, any]:
        if not labels:
            return (0.0, -1, None)
        first_label = labels[0] if labels else None
        if first_label is not None and isinstance(first_label, (list, np.ndarray)):
            total = len(labels)
            if total == 0:
                return (0.0, -1, None)
            combo_tuples = []
            for lab in labels:
                if isinstance(lab, (list, np.ndarray)):
                    combo_tuples.append(tuple((int(x) for x in lab)))
                else:
                    combo_tuples.append((int(lab),))
            combo_counts = Counter(combo_tuples)
            num_unique_combos = len(combo_counts)
            max_count = max(combo_counts.values())
            purity = max_count / total
            combo_major = combo_counts.most_common(1)[0][0]
            combo_major_list = list(combo_major)
            if self.enable_multi_label_vote:
                max_len = max((len(l) if isinstance(l, (list, np.ndarray)) else 1 for l in labels))
                mat = np.zeros((total, max_len), dtype=float)
                for i, lab in enumerate(labels):
                    arr = np.array(lab, dtype=float) if isinstance(lab, (list, np.ndarray)) else np.array([float(lab)])
                    arr = arr[:max_len]
                    mat[i, :len(arr)] = arr
                per_label_ratio = mat.mean(axis=0)
                threshold = self.multi_label_vote_gamma
                corrected_vec = (per_label_ratio >= threshold).astype(int).tolist()
                has_positive_labels = False
                for lab in labels:
                    if isinstance(lab, (list, np.ndarray)):
                        if any((int(x) > 0 for x in lab)):
                            has_positive_labels = True
                            break
                    elif int(lab) > 0:
                        has_positive_labels = True
                        break
                if sum(corrected_vec) == 0 and has_positive_labels:
                    lower_threshold = min(0.3, threshold * 0.6)
                    corrected_vec_lower = (per_label_ratio >= lower_threshold).astype(int).tolist()
                    if sum(corrected_vec_lower) > 0:
                        corrected_vec = corrected_vec_lower
                        corrected_label = corrected_vec
                    else:
                        max_ratio_idx = np.argmax(per_label_ratio)
                        max_ratio = per_label_ratio[max_ratio_idx]
                        if max_ratio > 0:
                            corrected_vec = [0] * len(per_label_ratio)
                            corrected_vec[max_ratio_idx] = 1
                            corrected_label = corrected_vec
                        elif combo_counts and len(combo_counts) > 0:
                            combo_major = combo_counts.most_common(1)[0][0]
                            corrected_label = list(combo_major)
                            if sum(corrected_label) == 0:
                                corrected_vec = [0] * len(per_label_ratio)
                                corrected_vec[0] = 1
                                corrected_label = corrected_vec
                        else:
                            corrected_vec = [0] * len(per_label_ratio)
                            corrected_vec[0] = 1
                            corrected_label = corrected_vec
                else:
                    corrected_label = corrected_vec
                per_label_ratio_list = per_label_ratio.tolist() if isinstance(per_label_ratio, np.ndarray) else per_label_ratio
                return (purity, corrected_label, per_label_ratio_list)
            else:
                majority_label = combo_major_list if combo_major_list else [-1]
                max_len = max((len(l) if isinstance(l, (list, np.ndarray)) else 1 for l in labels)) if labels else 1
                mat = np.zeros((total, max_len), dtype=float)
                for i, lab in enumerate(labels):
                    arr = np.array(lab, dtype=float) if isinstance(lab, (list, np.ndarray)) else np.array([float(lab)])
                    arr = arr[:max_len]
                    mat[i, :len(arr)] = arr
                per_label_ratio = mat.mean(axis=0)
                per_label_ratio_list = per_label_ratio.tolist() if isinstance(per_label_ratio, np.ndarray) else per_label_ratio
                return (purity, majority_label, per_label_ratio_list)
        else:
            first_label = labels[0] if labels else None
            if first_label is not None and isinstance(first_label, (list, np.ndarray)):
                label_arr = np.array(first_label, dtype=float)
                if len(label_arr) > 1 and np.sum(label_arr) == 1:
                    total = len(labels)
                    if total == 0:
                        return (0.0, -1, None)
                    max_len = max((len(l) if isinstance(l, (list, np.ndarray)) else 1 for l in labels))
                    mat = np.zeros((total, max_len), dtype=float)
                    for i, lab in enumerate(labels):
                        arr = np.array(lab, dtype=float) if isinstance(lab, (list, np.ndarray)) else np.array([float(lab)])
                        arr = arr[:max_len]
                        mat[i, :len(arr)] = arr
                    per_label_ratio = mat.mean(axis=0)
                    label_counts = Counter([tuple(l) if isinstance(l, (list, np.ndarray)) else (l,) for l in labels])
                    majority_label_tuple = label_counts.most_common(1)[0][0]
                    majority_label = list(majority_label_tuple) if isinstance(majority_label_tuple, tuple) else [majority_label_tuple]
                    max_count = max(label_counts.values())
                    purity = max_count / total
                    per_label_ratio_list = per_label_ratio.tolist() if isinstance(per_label_ratio, np.ndarray) else per_label_ratio
                    return (purity, majority_label, per_label_ratio_list)
            label_counts = Counter(labels)
            total = len(labels)
            if total == 0:
                return (0.0, -1, None)
            max_count = max(label_counts.values())
            majority_label_int = label_counts.most_common(1)[0][0]
            purity = max_count / total
            if labels:
                max_label = max((int(l) if isinstance(l, (int, np.integer)) else int(l[0]) if isinstance(l, (list, np.ndarray)) else 0 for l in labels))
                num_classes = max_label + 1
                per_label_ratio = np.zeros(num_classes, dtype=float)
                for label in labels:
                    label_idx = int(label) if isinstance(label, (int, np.integer)) else int(label[0]) if isinstance(label, (list, np.ndarray)) else 0
                    if 0 <= label_idx < num_classes:
                        per_label_ratio[label_idx] += 1.0
                per_label_ratio /= total
                per_label_ratio_list = per_label_ratio.tolist()
                majority_label_onehot = [0] * num_classes
                majority_label_idx = int(majority_label_int)
                if 0 <= majority_label_idx < num_classes:
                    majority_label_onehot[majority_label_idx] = 1
                majority_label = majority_label_onehot
                return (purity, majority_label, per_label_ratio_list)
            return (purity, majority_label, None)

    def kmeans_cluster(self, features: np.ndarray, labels, n_clusters: int, sample_indices: Optional[np.ndarray]=None) -> List[GranularBall]:
        from sklearn.cluster import KMeans, MiniBatchKMeans
        if len(features) == 0:
            return []
        if n_clusters <= 0:
            n_clusters = 1
        if len(features) < n_clusters:
            n_clusters = max(1, len(features))
        if sample_indices is None:
            sample_indices = np.arange(len(features))
        else:
            sample_indices = np.array(sample_indices)
            if len(sample_indices) != len(features):
                sample_indices = np.arange(len(features))
        if len(features) == 1:
            if isinstance(labels, (list, np.ndarray)) and len(labels) > 0:
                first_label = labels[0] if isinstance(labels, (list, np.ndarray)) else labels
                if isinstance(first_label, (list, np.ndarray)):
                    cluster_labels_list = [first_label]
                else:
                    cluster_labels_list = [first_label]
            else:
                cluster_labels_list = []
            purity, corrected_label, per_label_ratio = self.calculate_purity(cluster_labels_list)
            ball = GranularBall(center=features[0], samples=[features[0].tolist()], sample_indices=[int(sample_indices[0])], labels=cluster_labels_list, purity=purity, corrected_label=corrected_label, per_label_ratio=per_label_ratio)
            return [ball]
        n_samples = len(features)
        if n_samples < 10000:
            use_minibatch = False
        elif n_samples < 50000:
            use_minibatch = True
        else:
            use_minibatch = True
        if use_minibatch:
            batch_size = max(100, min(10000, n_samples // 10))
            kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=1, init='random', batch_size=batch_size, max_iter=300, verbose=0)
        else:
            kmeans_algorithm = 'lloyd' if n_clusters == 1 else 'elkan'
            kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=1, init='random', max_iter=300, algorithm=kmeans_algorithm, verbose=0)
        cluster_labels = kmeans.fit_predict(features)
        balls = []
        for cluster_id in range(n_clusters):
            mask = cluster_labels == cluster_id
            cluster_features = features[mask]
            relative_indices = np.where(mask)[0]
            if len(cluster_features) == 0:
                continue
            original_indices = sample_indices[relative_indices].tolist()
            if isinstance(labels, (list, np.ndarray)) and len(labels) > 0:
                if isinstance(labels[0], (list, np.ndarray)):
                    relative_indices_list = relative_indices.tolist() if isinstance(relative_indices, np.ndarray) else list(relative_indices)
                    cluster_labels_list = [labels[i] for i in relative_indices_list]
                elif isinstance(labels, np.ndarray):
                    cluster_labels_list = labels[mask].tolist()
                else:
                    relative_indices_list = relative_indices.tolist()
                    cluster_labels_list = [labels[i] for i in relative_indices_list]
            else:
                cluster_labels_list = []
            center = np.mean(cluster_features, axis=0)
            purity, corrected_label, per_label_ratio = self.calculate_purity(cluster_labels_list)
            ball = GranularBall(center=center, samples=cluster_features.tolist(), sample_indices=original_indices, labels=cluster_labels_list, purity=purity, corrected_label=corrected_label, per_label_ratio=per_label_ratio)
            balls.append(ball)
        return balls

    def build_granular_balls(self, features: np.ndarray, labels: np.ndarray, sample_indices: Optional[np.ndarray]=None, suppress_info_logs: bool=False) -> List[GranularBall]:
        if len(features) == 0:
            return []
        if sample_indices is None:
            sample_indices = np.arange(len(features))
        if len(sample_indices) != len(features):
            sample_indices = np.arange(len(features))

        initial_k = min(self._count_category_combinations(labels), len(features), self.max_clusters)
        initial_k = max(1, initial_k)
        queue = deque(self.kmeans_cluster(features, labels, initial_k, sample_indices=sample_indices))
        granular_balls: List[GranularBall] = []
        max_split_ops = max(len(features) * 4, 1)
        split_ops = 0

        while queue:
            ball = queue.popleft()
            if ball.purity < self.purity_threshold and len(ball.samples) >= 2 and split_ops < max_split_ops:
                cluster_features = np.array(ball.samples)
                cluster_labels = ball.labels
                cluster_indices = np.array(ball.sample_indices)
                n_subclusters = self._split_cluster_count(cluster_labels, len(cluster_features))
                sub_balls = self.kmeans_cluster(
                    cluster_features,
                    cluster_labels,
                    n_subclusters,
                    sample_indices=cluster_indices,
                )
                split_ops += 1
                if len(sub_balls) <= 1 or not any(
                    len(sub_ball.samples) < len(ball.samples) for sub_ball in sub_balls
                ):
                    granular_balls.append(ball)
                else:
                    queue.extend(sub_balls)
            else:
                granular_balls.append(ball)
        return granular_balls

    def get_centers_and_labels(self, balls: List[GranularBall]) -> Tuple[np.ndarray, any]:
        if len(balls) == 0:
            return (np.array([]), np.array([]))
        centers = np.array([ball.center for ball in balls])
        corrected_labels_list = [ball.corrected_label for ball in balls]
        if corrected_labels_list and len(corrected_labels_list) > 0:
            first_label = corrected_labels_list[0]
            if isinstance(first_label, (list, np.ndarray)):
                labels = []
                for label in corrected_labels_list:
                    if isinstance(label, np.ndarray):
                        labels.append([int(x) for x in label.tolist()])
                    elif isinstance(label, list):
                        labels.append([int(x) for x in label])
                    else:
                        labels.append([int(label)])
            else:
                labels = np.array([int(label) for label in corrected_labels_list])
        else:
            labels = np.array([])
        return (centers, labels)

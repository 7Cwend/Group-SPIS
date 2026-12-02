import numpy as np
import time
import warnings
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.cluster import KMeans
from scipy.special import expit  # smooth Sigmoid activation
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone
from sklearn.utils.validation import check_is_fitted

warnings.filterwarnings('ignore')

class GroupSpIS(BaseEstimator, MetaEstimatorMixin):
    """
    Improved instance selection algorithm (Group-SPIS) based on stratified
    clustering, dynamic multi-objective optimization, and hybrid selection.

    Core components:
    1. Structure level: stratified clustering grouping + center/boundary hybrid selection
    2. Optimization level: VA-HU (Adam + BB) hybrid update strategy
    3. Objective level: dynamic adaptive multi-objective optimization (Dynamic DMO)
    """
    
    def __init__(self, 
                n_groups=50,
                max_iterations=300,
                convergence_threshold=1e-6,
                perturbation_size=0.05,
                gradient_averaging=10,
                adam_learning_rate=0.1,
                adam_beta1=0.9,
                lambda_start=0.2,  # initial dynamic weight (accuracy-oriented)
                lambda_end=0.8,    # final dynamic weight (compression-oriented)
                boundary_ratio=0.3 # ratio of boundary instances in hybrid selection
                ):
    
        self.n_groups = n_groups
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        self.perturbation_size = perturbation_size
        self.gradient_averaging = gradient_averaging
        
        # Optimizer parameters
        self.adam_learning_rate = adam_learning_rate
        self.adam_beta1 = adam_beta1
        
        # Dynamic multi-objective parameters
        self.lambda_start = lambda_start
        self.lambda_end = lambda_end
        
        # Hybrid selection parameters
        self.boundary_ratio = boundary_ratio
        
        # Runtime state
        self.optimization_history = []
        self.clustering_metrics = {}
        
    def stratified_clustering_grouping(self, X, y):
        """
        [Innovation 1 - structure level] Stratified clustering grouping.
        It first splits the data by class and then runs K-Means inside each class,
        reducing N samples to K representative groups.
        """
        n_samples = len(X)
        
        # === No grouping: every sample forms its own group ===
        if self.n_groups >= n_samples:
            print(f"n_groups >= n_samples detected; using the fast mapping mode (skipping clustering)...")
            start_t = time.time()
            groups = []
            for i in range(n_samples):
                groups.append({
                    "indices": np.array([i]),       # the group contains a single sample
                    "sorted_indices": np.array([0]), # relative index is 0
                    "size": 1,
                    "class_id": y[i],
                    "group_id": i
                })
            self.clustering_metrics['time'] = time.time() - start_t
            return groups, n_samples
        
        unique_classes, class_counts = np.unique(y, return_counts=True)
        
        # Adjust the target number of groups so that it stays within [n_classes, n_samples]
        actual_target_groups = max(min(self.n_groups, n_samples), len(unique_classes))
        # actual_target_groups = len(unique_classes)
        # Allocate groups to classes proportionally to their sample counts
        class_group_allocation = {}
        remainders = {}
        for class_id, class_num in zip(unique_classes, class_counts):
            class_ratio = class_num / n_samples
            ideal = actual_target_groups * class_ratio
            class_group_allocation[class_id] = max(1, int(ideal))
            remainders[class_id] = ideal - class_group_allocation[class_id]
            
        # Distribute the remaining groups, starting with the largest fractional parts
        allocated = sum(class_group_allocation.values())
        need = actual_target_groups - allocated
        sorted_rem = sorted(remainders.items(), key=lambda x: x[1], reverse=True)
        for class_id, _ in sorted_rem[:need]:
            class_group_allocation[class_id] += 1
            
        groups = []
        group_id_counter = 0
        
        print(f"Running stratified clustering: {n_samples} samples -> {actual_target_groups} target groups")
        start_t = time.time()
        
        for class_id in unique_classes:
            indices = np.where(y == class_id)[0]
            if len(indices) == 0: continue
            
            X_class = X[indices]
            n_clusters = class_group_allocation[class_id]
            
            # Run K-Means on the current class
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=5)
            labels = kmeans.fit_predict(X_class)
            centers = kmeans.cluster_centers_
            
            for cid in range(n_clusters):
                cluster_mask = (labels == cid)
                cluster_indices = indices[cluster_mask]
                
                if len(cluster_indices) > 0:
                    # Compute distances to the centroid and sort them
                    centroid = centers[cid]
                    dists = np.linalg.norm(X[cluster_indices] - centroid, axis=1)
                    sorted_local_indices = np.argsort(dists) # 0 = closest, -1 = farthest
                    
                    groups.append({
                        "indices": cluster_indices,     # original (global) indices
                        "sorted_indices": sorted_local_indices, # relative indices sorted by distance
                        "size": len(cluster_indices),
                        "class_id": class_id,
                        "group_id": group_id_counter
                    })
                    group_id_counter += 1
                    
        self.clustering_metrics['time'] = time.time() - start_t
        return groups, len(groups)

    def probabilistic_hybrid_selection(self, w, groups):
        """
        [Innovation 1 - structure level] Fine-grained hybrid selection.
        The group weights determine how many instances to keep, and both
        center (prototype) and boundary instances are selected.
        """
        # Map the weights smoothly to selection ratios in (0, 1) with a Sigmoid
        selection_ratios = expit(w)
        selected_indices = []
        
        for i, group in enumerate(groups):
            group_indices = group["indices"]
            sorted_idx = group["sorted_indices"] # [closest ... farthest]
            n_total = group["size"]
            
            # Number of instances to keep from this group
            ratio = selection_ratios[i]
            if n_total == 1:
                # Single-sample group (w/o Grouping mode): follow the probability threshold strictly, so it may keep none
                n_select = 1 if ratio >= 0.5 else 0
            else:
                # Regular group (Group-SPIS mode): keep at least one instance to avoid losing groups under class imbalance
                n_select = max(1, int(ratio * n_total))
            
            # Skip the group if nothing is selected
            if n_select == 0:
                continue
            
            # Keep the whole group if the quota exceeds its size
            if n_select >= n_total:
                selected_indices.extend(group_indices)
                continue
            
            # --- Core logic of hybrid selection ---
            # Split the quota between center instances (representativeness) and boundary instances (discriminability)
            n_boundary = int(n_select * self.boundary_ratio)
            n_center = n_select - n_boundary
            
            current_selected_local = []
            
            # 1. Select center instances (smallest distance to the centroid)
            if n_center > 0:
                current_selected_local.extend(sorted_idx[:n_center])
                
            # 2. Select boundary instances (largest distance to the centroid)
            if n_boundary > 0:
                # Note: take them from the end of the sorted list
                current_selected_local.extend(sorted_idx[-n_boundary:])
            
            # Convert relative indices to global indices
            current_selected_local = np.array(current_selected_local, dtype=int)
            selected_indices.extend(group_indices[current_selected_local])
            
        return np.array(selected_indices, dtype=int), selection_ratios

    def dynamic_objective_function(self, selected_indices, X, y, wrapper, lambda_t):
        """
        [Innovation 3 - objective level] Dynamic adaptive multi-objective optimization.
        J = (1 - lambda_t) * Accuracy + lambda_t * Compression_Reward
        lambda_t grows with the iterations, steering the model smoothly from
        accuracy towards compression.
        """
        if len(selected_indices) == 0:
            return 0.0, 0.0, -1.0 # penalize the empty subset
        
        # Split training/validation (using OOB or a simple split; here the unselected samples serve as validation)
        # Note: a rigorous wrapper would use internal CV; the remaining samples are used here for speed
        mask = np.ones(len(X), dtype=bool)
        mask[selected_indices] = False
        
        X_train_sub = X[selected_indices]
        y_train_sub = y[selected_indices]
        
        X_val = X[mask]
        y_val = y[mask]
        
        # If every sample is selected, there is no validation set; return the base score
        if len(X_val) == 0:
            # The accuracy cannot be computed in this case; assume 1.0 with zero compression
            accuracy = 1.0 
        else:
            wrapper.fit(X_train_sub, y_train_sub)
            y_pred = wrapper.predict(X_val)
            accuracy = accuracy_score(y_val, y_pred)
            
        # Compression reward in [0, 1]; higher is better
        compression_rate = 1.0 - (len(selected_indices) / len(X))
        
        # Dynamically weighted objective
        # Small lambda_t early on -> accuracy matters most
        # Large lambda_t later on -> compression matters most
        objective_value = (1 - lambda_t) * accuracy + lambda_t * compression_rate
        
        return accuracy, compression_rate, objective_value

    def gradient_estimation(self, w, groups, X, y, wrapper, lambda_t):
        """
        SPSA gradient estimation (the unstable control variate has been removed,
        so this is plain SPSA).
        """
        K = len(w)
        g_list = []
        # rng = np.random.default_rng(seed=38)
        
        # Average the gradient over several perturbations
        for _ in range(self.gradient_averaging):
            # Draw a Rademacher perturbation vector (+1, -1)
            delta = np.random.choice([-1, 1], size=K)
            
            # Perturbed weights
            w_plus = w + self.perturbation_size * delta
            w_minus = w - self.perturbation_size * delta
            
            # Build the corresponding instance subsets
            idx_plus, _ = self.probabilistic_hybrid_selection(w_plus, groups)
            idx_minus, _ = self.probabilistic_hybrid_selection(w_minus, groups)
            
            # Evaluate the objective function
            _, _, J_plus = self.dynamic_objective_function(idx_plus, X, y, wrapper, lambda_t)
            _, _, J_minus = self.dynamic_objective_function(idx_minus, X, y, wrapper, lambda_t)
            
            # Estimate the gradient
            # Gradient estimate: g = (J+ - J-) / (2 * c * delta)
            # delta is +/-1, so dividing by delta is the same as multiplying by delta
            g_est = (J_plus - J_minus) / (2 * self.perturbation_size) * delta
            g_list.append(g_est)
            
        return np.mean(g_list, axis=0)
    
    def va_hu_update(self, w, g_prev, g_curr, iteration, w_prev=None):
        """
        [Innovation 2 - optimization level] Full VA-HU (Variance-Aware Hybrid Update):
        Adam combined with the standard BB step size, with numerical safeguards.
        """
        # 1. Noise detection and mixing coefficient alpha
        # Use the variance of the gradient as the noise indicator
        noise_level = np.var(g_curr)
        
        # Adapt alpha dynamically:
        # High noise -> rely on Adam (alpha -> 1.0)
        # Low noise  -> rely on BB (alpha -> 0.0)
        # The threshold 1e-5 is empirical and can be tuned for the data normalization
        alpha = 1.0 if noise_level > 1e-5 else 0.3 
        
        # --- A. Full Adam update ---
        # Initialize the state
        if not hasattr(self, 'm'):
            self.m = np.zeros_like(w)
            self.v = np.zeros_like(w)
            
        beta1, beta2 = 0.9, 0.999
        epsilon = 1e-8
        
        # Update the first moment (momentum)
        self.m = beta1 * self.m + (1 - beta1) * g_curr
        # Update the second moment (velocity/variance) - the key part missing from the simplified version
        self.v = beta2 * self.v + (1 - beta2) * (g_curr ** 2)
        
        # Bias correction
        t = iteration + 1
        m_hat = self.m / (1 - beta1 ** t)
        v_hat = self.v / (1 - beta2 ** t)
        
        # Adam step direction
        step_adam = self.adam_learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
        
        # --- B. Full BB update ---
        step_bb = np.zeros_like(w)
        
        # A true BB step requires the weight history of the previous iteration
        if iteration > 0 and w_prev is not None:
            # s_k = w_{k} - w_{k-1} (weight change)
            # y_k = g_{k} - g_{k-1} (gradient change)
            s_k = w - w_prev
            y_k = g_curr - g_prev
            
            # Dot products
            dot_sy = np.dot(s_k, y_k)
            dot_ss = np.dot(s_k, s_k)
            
            # Barzilai-Borwein step size: alpha = (s's) / (s'y)
            # The denominator must be non-zero and positive to guarantee positive definiteness
            if dot_sy > 1e-10:
                bb_step_size = dot_ss / dot_sy
                # Clipping safeguard mentioned in the paper
                bb_step_size = np.clip(bb_step_size, 0.001, 1.0)
                step_bb = bb_step_size * g_curr
            else:
                # Fall back to plain gradient descent when the curvature estimate is unreliable
                step_bb = 0.01 * g_curr 
        else:
            # No history in the first iteration; use Adam or a small SGD step
            step_bb = 0.01 * g_curr

        # --- C. Hybrid update ---
        # Final update amount
        delta_w = alpha * step_adam + (1 - alpha) * step_bb
        
        w_new = w + delta_w
        
        # Clip the weights to avoid overflow
        w_new = np.clip(w_new, -5.0, 5.0)
        
        return w_new
    
    def fit(self, X, y, wrapper):
        """
        Main training loop.
        """
        start_time = time.time()
        
        # 1. Stratified clustering grouping (dimensionality reduction)
        self.groups, self.K = self.stratified_clustering_grouping(X, y)
        
        # 2. Initialize the weights (0 maps to Sigmoid 0.5, i.e. 50% selected initially)
        w = np.zeros(self.K)
        w_prev = None  # initialize w_prev
        g_prev = np.zeros(self.K)
        
        self.best_J = -np.inf
        self.best_w = w.copy()
        
        print(f"Starting Group-SpIS optimization (Max Iter={self.max_iterations})")
        
        # Early stopping
        early_stop_count = 0
        max_early_stop = 10
        convergence_threshold = 1e-6
        J_prev = -np.inf
        
        for iteration in range(self.max_iterations):
            # Compute the current dynamic weight lambda_t
            # Linear schedule: from lambda_start up to lambda_end
            progress = iteration / self.max_iterations
            lambda_t = self.lambda_start + (self.lambda_end - self.lambda_start) * progress
            
            # 1. Gradient estimation (SPSA)
            g_curr = self.gradient_estimation(w, self.groups, X, y, wrapper,  lambda_t)
            
            # 2. Update the weights (VA-HU)
            w_new = self.va_hu_update(w, g_prev, g_curr, iteration, w_prev)
            
            w_prev = w.copy() 
            w = w_new
            g_prev = g_curr.copy()
            
            # 3. Evaluation and logging
            current_indices, ratios = self.probabilistic_hybrid_selection(w, self.groups)
            acc, comp, J_val = self.dynamic_objective_function(current_indices, X, y, wrapper, lambda_t)
            
            # Record the history
            self.optimization_history.append({
                'iter': iteration,
                'lambda': lambda_t,
                'accuracy': acc,
                'compression': comp,
                'J': J_val,
                'n_selected': len(current_indices)
            })
            
            # Early-stopping check
            if abs(J_val - J_prev) < convergence_threshold:
                early_stop_count += 1
                if early_stop_count >= max_early_stop:
                    print(f"Early stopping at iteration {iteration}, J change: {abs(J_val - J_prev):.10f}")
                    break
            else:
                early_stop_count = 0
            
            # Keep the best result found so far (based on the current J, or a separate validation J)
            if J_val > self.best_J:
                self.best_J = J_val
                self.best_w = w.copy()
                
            # # Print progress
            # if (iteration + 1) % 10 == 0:
            #     print(f"Iter {iteration+1:03d} | λ={lambda_t:.2f} | Acc={acc:.4f} | Comp={comp:.4f} | J={J_val:.4f} | Sel={len(current_indices)}")
        
        # Training finished; build the final subset from the best weights
        self.final_selection_indices_, _ = self.probabilistic_hybrid_selection(self.best_w, self.groups)
        self.training_time = time.time() - start_time
        
        print(f"Training finished in {self.training_time:.2f}s. Finally selected: {len(self.final_selection_indices_)}/{len(X)}")
        return self

    def get_selected_indices(self):
        check_is_fitted(self, ['final_selection_indices_'])
        return self.final_selection_indices_
    
    def evaluate_performance(self, X_train, y_train, X_test, y_test, wrapper):
        if len(self.final_selection_indices_) == 0:
            return 0.0, 0.0
            
        model = clone(wrapper)
        model.fit(X_train[self.final_selection_indices_], y_train[self.final_selection_indices_])
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        compression = 1 - (len(self.final_selection_indices_) / len(X_train))
        
        return acc, compression

def cross_validation(X, y, wrapper, n_folds=5):
    """
    Run the cross-validation experiment.
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    results = {
        # Metrics on the full training set
        'full_accuracy': [],
        'full_train_time': [],
        
        # Metrics after instance selection
        'selected_accuracy': [],
        'compression_rate': [],
        'training_time': [],  
        'n_selected': [] 
    }
    
    fold = 1
    for train_idx, test_idx in skf.split(X, y):
        print(f"\n=== Group-SpIS Fold {fold}/{n_folds} ===")
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # 1. Evaluate the full training set
        print("  > Evaluating Full Training Set...")
        full_model = clone(wrapper)
        
        t0_full = time.time()
        full_model.fit(X_train, y_train)
        time_full = time.time() - t0_full
        
        y_pred_full = full_model.predict(X_test)
        acc_full = accuracy_score(y_test, y_pred_full)
        
        results['full_accuracy'].append(acc_full)
        results['full_train_time'].append(time_full)
        print(f"    - Full Acc: {acc_full:.4f} (Time: {time_full:.2f}s)")
        
        # 2. Run instance selection
        print(f"  > Running Instance Selection (Group-SpIS)...")
        selector = GroupSpIS(n_groups=len(X_train))
        selector.fit(X_train, y_train, wrapper)
        acc_selected, compression = selector.evaluate_performance(
            X_train, y_train, X_test, y_test, wrapper
        )
        n_selected = len(selector.get_selected_indices())
        
        results['selected_accuracy'].append(acc_selected)
        results['compression_rate'].append(compression)
        results['training_time'].append(selector.training_time) 
        results['n_selected'].append(n_selected)
        
        print(f"    - Selected Acc: {acc_selected:.4f} | Compression: {compression:.4f}")
        print(f"    - Selected Size: {n_selected}/{len(X_train)}")
        fold += 1
        
    return results

if __name__ == "__main__":
    # Test with a sample dataset
    from sklearn.tree import DecisionTreeClassifier
    from openml import tasks
    
    try:
        task = tasks.get_task(task_id=23)
        X, y = task.get_X_and_y()
        dataset_name = task.get_dataset(download_data=False).name
        print(f'--------- Processing Dataset: {dataset_name} ---------')
    except:
        print("OpenML not configured or dataset unavailable. Generating synthetic data.")
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=100, n_features=20, random_state=42)
        
    # Use a decision tree as the wrapper classifier
    wrapper = DecisionTreeClassifier(max_depth=5, random_state=42)
    
    results = cross_validation(X, y, wrapper)
    
    print("\n=== Final Summary ===")
    print(f"Full Dataset Mean Accuracy:  {np.mean(results['full_accuracy']):.4f}")
    print(f"Selected Subset Mean Accuracy {np.mean(results['selected_accuracy']):.4f}")
    print(f"Mean Compression: {np.mean(results['compression_rate']):.4f}")
    print(f"Mean Training Time: {np.mean(results['training_time']):.2f}s")
    print(f"Mean Selected Instances: {np.mean(results['n_selected']):.2f}")

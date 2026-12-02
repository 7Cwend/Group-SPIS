import numpy as np
from sklearn.base import clone
from sklearn.base import BaseEstimator, MetaEstimatorMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.utils.validation import check_X_y, check_is_fitted
import time

class FCNN(BaseEstimator, MetaEstimatorMixin):
    """
    Fast Condensed Nearest Neighbor (FCNN) rule for instance selection (FCNN1 variant).
    """
    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y):
        """
        Run the FCNN algorithm for instance selection.
        """
        start_time = time.time()
        X, y = check_X_y(X, y, accept_sparse=False)
        self.classes_ = np.unique(y)
        n_samples = X.shape[0]
        
        # Indices of all samples
        all_indices = np.arange(n_samples)
        
        # --- Step 1: Initialization ---
        # Each class is initialized with the real instance closest to its centroid
        S_indices = []
        
        for label in self.classes_:
            # Samples of the current class
            class_mask = (y == label)
            X_class = X[class_mask]
            indices_class = all_indices[class_mask]
            
            if len(X_class) == 0:
                continue
            
            # Compute the geometric centroid
            centroid = np.mean(X_class, axis=0).reshape(1, -1)
            
            # Find the real sample closest to the centroid
            dists = euclidean_distances(X_class, centroid)
            nearest_idx_in_subset = np.argmin(dists)
            S_indices.append(indices_class[nearest_idx_in_subset])
            
        # Convert to a set for fast membership tests
        S = set(S_indices)
        
        # --- Step 2: Iteration ---
        iteration = 0
        while True:
            iteration += 1
            # Convert S to a list for indexing
            S_list = list(S)
            
            # Unselected set T-S (when computing Voronoi cells, all points of T covered by s are usually considered)
            # Traverse T-S to update nearest and rep
            unselected_indices = list(set(all_indices) - S)
            
            if not unselected_indices:
                break
            
            X_S = X[S_list]
            y_S = y[S_list]
            
            X_U = X[unselected_indices]
            y_U = y[unselected_indices]
            
            # Distances from unselected points to all current points in S
            # Shape: (number of unselected samples, number of current subset samples)
            dists = euclidean_distances(X_U, X_S)
            
            # Nearest neighbor in S for each unselected point
            # This defines the Voronoi cell
            nearest_in_S_indices = np.argmin(dists, axis=1) # index into S_list
            min_dists = np.min(dists, axis=1) # distance value
            
            # Candidate points to add for each p in S
            # Key: index of the point in S; value: (distance, candidate point index)
            candidates = {} 
            
            for i, u_idx in enumerate(unselected_indices):
                s_list_idx = nearest_in_S_indices[i] # index of the nearest neighbor in S
                s_global_idx = S_list[s_list_idx]    # global index of the nearest neighbor in S
                
                # Check whether this is an "enemy": its label differs from the nearest neighbor
                if y[u_idx] != y[s_global_idx]:
                    dist = min_dists[i]
                    
                    # For FCNN1, pick the nearest enemy for each representative point
                    # Update the candidate if s has no enemy yet or a closer one is found
                    if s_global_idx not in candidates:
                        candidates[s_global_idx] = (dist, u_idx)
                    else:
                        if dist < candidates[s_global_idx][0]:
                            candidates[s_global_idx] = (dist, u_idx)
            
            # --- Step 3: Update and termination ---
            # Collect all representative points found in this iteration
            new_points = set()
            for s_idx, (dist, enemy_idx) in candidates.items():
                new_points.add(enemy_idx)
            
            # Remove points already in S (guaranteed by the set difference, kept as a double check)
            new_unique = new_points - S
            
            # Stop when no new point is added
            if not new_unique:
                break
                
            S.update(new_unique)
            # print(f"Iteration {iteration}: Added {len(new_unique)} instances.")

        self.final_selection_indices_ = np.array(list(S))
        self.training_time = time.time() - start_time
        return self

    def get_selected_indices(self):
        check_is_fitted(self, ['final_selection_indices_'])
        return self.final_selection_indices_

    def evaluate_performance(self, X_train, y_train, X_test, y_test, wrapper):
        """
        Train the wrapper model on the selected subset and evaluate it on the test set.
        """
        if len(self.final_selection_indices_) == 0:
            return 0.0, 0.0
        
        X_sub = X_train[self.final_selection_indices_]
        y_sub = y_train[self.final_selection_indices_]
        
        model = clone(wrapper)
        model.fit(X_sub, y_sub)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        compression = 1.0 - (len(self.final_selection_indices_) / X_train.shape[0])
        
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
        print(f"\n=== FCNN Fold {fold}/{n_folds} ===")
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
        print(f"  > Running Instance Selection (FCNN)...")
        selector = FCNN()
        selector.fit(X_train, y_train)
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
        X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
        
    # Use a decision tree as the wrapper classifier
    wrapper = DecisionTreeClassifier(max_depth=5, random_state=42)
    
    results = cross_validation(X, y, wrapper)
    
    print("\n=== Final Summary ===")
    print(f"Full Dataset Mean Accuracy:  {np.mean(results['full_accuracy']):.4f}")
    print(f"Selected Subset Mean Accuracy {np.mean(results['selected_accuracy']):.4f}")
    print(f"Mean Compression: {np.mean(results['compression_rate']):.4f}")
    print(f"Mean Training Time: {np.mean(results['training_time']):.2f}s")
    print(f"Mean Selected Instances: {np.mean(results['n_selected']):.2f}")

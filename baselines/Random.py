import numpy as np
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone
from sklearn.utils.validation import check_X_y, check_is_fitted
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
import time

class RandomInstanceSelector(BaseEstimator, MetaEstimatorMixin):
    """
    Random instance selection baseline.
    """
    def __init__(self, n_instances_to_select=None, random_state=42):
        """
        Parameters
        ----------
        n_instances_to_select : int
            Exact number of instances to draw (matched to the Group-SPIS subset size).
        """
        self.n_instances_to_select = n_instances_to_select
        self.random_state = random_state

    def fit(self, X, y):
        start_time = time.time()
        X, y = check_X_y(X, y, accept_sparse=True)
        self.rng = np.random.default_rng(self.random_state)
        n_samples = X.shape[0]
        
        # Safety check
        target_n = self.n_instances_to_select
        if target_n is None:
            raise ValueError("n_instances_to_select must be set before calling fit.")
        if target_n > n_samples:
            target_n = n_samples
        if target_n <= 0:
            # If Group-SPIS selected 0 instances, Random also selects 0 (normally handled outside)
            self.final_selection_indices_ = np.array([], dtype=int)
            self.training_time = time.time() - start_time
            return self

        # Draw indices uniformly without replacement
        self.final_selection_indices_ = self.rng.choice(
            n_samples, size=target_n, replace=False
        )
        
        self.training_time = time.time() - start_time
        return self

    def get_selected_indices(self):
        check_is_fitted(self, ['final_selection_indices_'])
        return self.final_selection_indices_

    def evaluate_performance(self, X_train, y_train, X_test, y_test, wrapper):
        if len(self.final_selection_indices_) == 0:
            return 0.0, 0.0
            
        model = clone(wrapper)
        X_sub = X_train[self.final_selection_indices_]
        y_sub = y_train[self.final_selection_indices_]
        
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
        print(f"\n=== Random Fold {fold}/{n_folds} ===")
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
        selector = RandomInstanceSelector(n_instances_to_select=500)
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

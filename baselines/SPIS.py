import numpy as np
import time
import warnings
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone
from sklearn.utils.validation import check_X_y, check_is_fitted
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

warnings.filterwarnings('ignore')

class SpIS(BaseEstimator, MetaEstimatorMixin):
    """
    Simultaneous Perturbation Instance Selection (SpIS) algorithm.
    """
    def __init__(self, cycles=8, cycle_size=50, m_grad_avg=10, c_perturb=0.05, amin=0.01, amax=1.00, random_state=42):
        self.cycles = cycles
        self.cycle_size = cycle_size
        self.m_grad_avg = m_grad_avg
        self.c_perturb = c_perturb
        self.amin = amin
        self.amax = amax
        self.random_state = random_state

    def _objective_function(self, X, y, w):
        """ Objective function: f(S) = y_c(S') / exp(|S'|/|T|) + (1 - exp(-10 / exp(|S'|/|T|))) """
        
        epsilon = 1e-9 
        selected_mask = w > 0
        
        # If no instance is selected, no valid model can be trained; return 0
        if not np.any(selected_mask): 
            return 0.0, 0.0, 0.0
        
        X_s, y_s = X[selected_mask], y[selected_mask]
        X_prime, y_prime = X[~selected_mask], y[~selected_mask]
        
        # If S' is empty, the performance cannot be evaluated; return 0
        if X_prime.shape[0] == 0: 
            return 0.0, 0.0, 0.0
        
        try:
            # Train the wrapper model
            model = clone(self.wrapper).fit(X_s, y_s)
            y_pred = model.predict(X_prime)
            y_c_S_prime = accuracy_score(y_prime, y_pred)
        except (ValueError, TypeError):
            # Handle the case where the selected subset contains only one class
            y_c_S_prime = 0.0
            
        # Compute the proportion |S'| / |T|
        prop_S_prime = X_prime.shape[0] / X.shape[0]
        
        # Compute the objective value
        perf_term = y_c_S_prime / (np.exp(prop_S_prime) + epsilon)
        penalty_term = 1 - np.exp(-10.0 / (np.exp(prop_S_prime) + epsilon))
        return y_c_S_prime, prop_S_prime, perf_term + penalty_term

    def _spis_cycle(self, X, y, w_initial):
        """Implements Algorithm 1: the inner optimization cycle."""
        w = np.copy(w_initial)
        
        # BB step size
        w_prev = np.zeros_like(w)
        g_prev = np.zeros_like(w)
        
        for k in range(self.cycle_size):
            # Gradient averaging
            grad_estimates = []
            for _ in range(self.m_grad_avg):
                r_k = self.rng.choice([-1.0, 1.0], size=w.shape[0])
                
                w_plus = w + self.c_perturb * r_k
                w_minus = w - self.c_perturb * r_k
                
                _, _, y_plus = self._objective_function(X, y, w_plus)
                _, _, y_minus = self._objective_function(X, y, w_minus)
                
                grad_est = (y_plus - y_minus) / (2 * self.c_perturb * r_k)
                grad_estimates.append(grad_est)
            g_k = np.mean(grad_estimates, axis=0)
            
            # Barzilai-Borwein (BB) step size
            if k == 0:
                a_k = self.amin  # First iteration uses the minimum step size
            else:
                delta_w = w - w_prev
                delta_g = g_k - g_prev

                dot_dw_dg = np.dot(delta_w, delta_g)
                dot_dw_dw = np.dot(delta_w, delta_w)
                
                # Avoid division by zero
                if np.abs(dot_dw_dg) < 1e-9:
                    a_k_hat = self.amax # Fall back when the gradient does not change
                else:
                    a_k_hat = dot_dw_dw / dot_dw_dg
                
                # Limit the gain
                a_k = np.clip(a_k_hat, self.amin, self.amax)
            
            # Update the history for the next iteration
            w_prev = np.copy(w)
            g_prev = np.copy(g_k)
            
            # Update the weights
            w = w - a_k * g_k
            
        return w

    def fit(self, X, y, wrapper):
        """
        Execute the main SpIS algorithm (Algorithm 2) to find the optimal instance subset.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training input samples.
        y : array-like of shape (n_samples,)
            Target labels.

        Returns
        -------
        self : object
            Returns the fitted estimator.
        """
        start_time = time.time()
        X, y = check_X_y(X, y, accept_sparse=True)
        self.rng = np.random.default_rng(self.random_state)
        self.wrapper = wrapper  
        n_samples = X.shape[0]
        
        # Initialize all weights to zero
        w = np.zeros(n_samples)
        
        # Initial cycle
        # print("Starting Initial Cycle...")
        w_current = self._spis_cycle(X, y, w)
        
        # Main loop  
        for i in range(self.cycles):
            # print(f"Starting Cycle {i+1}/{self.cycles}...")
            
            w_candidate_1 = self._spis_cycle(X, y, w_current)
            
            # Round the weights down to build the second candidate
            w_new_initial = np.floor(w_current)
            w_candidate_2 = self._spis_cycle(X, y, w_new_initial)
            
            # Evaluate both candidates and keep the better one
            _, _, score_1 = self._objective_function(X, y, w_candidate_1)
            _, _, score_2 = self._objective_function(X, y, w_candidate_2)
            
            # print(f"  - Candidate 1 Score: {score_1:.4f}")
            # print(f"  - Candidate 2 Score (Rescaled): {score_2:.4f}")
            
            if score_1 > score_2:
                w_current = w_candidate_1
                # print("  - Selected Candidate 1 (Continuous).")
            else:
                w_current = w_candidate_2
                # print("  - Selected Candidate 2 (Rescaled).")
        
        self.final_weights_ = w_current
        self.final_selection = np.where(self.final_weights_ > 0)[0]
        self.training_time = time.time() - start_time
        print(f"SpIS Training Completed: Time={self.training_time:.2f}s, "f"Selected Instances={len(self.final_selection)}/{n_samples}")
        
        if len(self.final_selection) == 0:
            print("Warning: SpIS selected zero instances. The model will not be usable.")
        
        return self
    
    def get_selected_indices(self):
        check_is_fitted(self, ['final_selection'])
        return self.final_selection
    
    def evaluate_performance(self, X_train, y_train, X_test, y_test, wrapper):
        """Evaluate the performance of the selected subset."""
        if len(self.final_selection) == 0:
            return 0.0, 0.0
        
        X_selected = X_train[self.final_selection]
        y_selected = y_train[self.final_selection]
        
        wrapper.fit(X_selected, y_selected)
        y_pred = wrapper.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        compression_rate = 1 - (len(self.final_selection) / len(X_train))
        
        return accuracy, compression_rate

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
        print(f"\n=== SpIS Fold {fold}/{n_folds} ===")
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
        print(f"  > Running Instance Selection (SPIS)...")
        selector = SpIS()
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

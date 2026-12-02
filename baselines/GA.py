import numpy as np
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone
from sklearn.utils.validation import check_X_y, check_is_fitted
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
import time
import warnings

warnings.filterwarnings('ignore')

class GeneticInstanceSelector(BaseEstimator, MetaEstimatorMixin):
    """
    Genetic algorithm (GA) for instance selection.
    """
    def __init__(self, n_population=50, n_generations=200, alpha=0.5, tournament_size=3, mutation_rate=0.01, crossover_rate=0.8, random_state=42):
        self.n_population = n_population
        self.n_generations = n_generations
        self.alpha = alpha
        self.tournament_size = tournament_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.random_state = random_state

    def _calculate_fitness(self, X, y, population, wrapper):
        """
        Compute the fitness of each chromosome, using the unselected samples as the validation set.
        """
        fitness_scores = []
        accuracies = []
        reductions = []
        
        n_samples = X.shape[0]
        
        for chromosome in population:
            # 1. Split the samples into S (selected) and S' (unselected) according to the chromosome
            selected_mask = chromosome == 1
            unselected_mask = ~selected_mask # logical negation
            
            n_selected = np.sum(selected_mask)
            n_unselected = np.sum(unselected_mask)
            
            # 2. Handle edge cases
            # Case A: nothing is selected -> no model can be trained
            # Case B: everything is selected -> there is no validation set (S' is empty)
            # Case C: the selected subset contains only one class -> the classifier cannot be trained
            if n_selected == 0 or n_unselected == 0:
                fitness_scores.append(0.0)
                accuracies.append(0.0)
                reductions.append(1.0 - n_selected/n_samples) # if everything is selected, Reduction = 0
                continue
                
            X_train_subset = X[selected_mask]
            y_train_subset = y[selected_mask]
            X_val_subset = X[unselected_mask]
            y_val_subset = y[unselected_mask]
            
            # Check the number of classes (at least two are required for classification)
            if len(np.unique(y_train_subset)) < 2:
                fitness_scores.append(0.0)
                accuracies.append(0.0)
                reductions.append(1.0 - n_selected/n_samples)
                continue
            
            # 3. Train and evaluate (train on S, test on S')
            try:
                model = clone(wrapper)
                model.fit(X_train_subset, y_train_subset)
                
                # Accuracy on the unselected samples
                acc = accuracy_score(y_val_subset, model.predict(X_val_subset))
            except Exception:
                acc = 0.0
            
            # 4. Compute the fitness (Equation 12)
            reduction = 1.0 - (n_selected / n_samples)
            fitness = self.alpha * acc + (1 - self.alpha) * reduction
            
            fitness_scores.append(fitness)
            accuracies.append(acc)
            reductions.append(reduction)
            
        return np.array(fitness_scores), np.array(accuracies), np.array(reductions)
    
    def fit(self, X, y, wrapper):
        start_time = time.time()
        X, y = check_X_y(X, y, accept_sparse=True)
        self.rng = np.random.default_rng(self.random_state)
        n_samples = X.shape[0]
        
        # 1. Initialize the population (random binary strings)
        # Shape: (population size, number of samples)
        population = self.rng.integers(0, 2, size=(self.n_population, n_samples))
        
        best_fitness_overall = -1
        best_chromosome_overall = None
        
        print(f"Starting GA (Pop={self.n_population}, Gens={self.n_generations})...")
        
        for gen in range(self.n_generations):
            # 2. Evaluate the fitness
            fitness, accs, reds = self._calculate_fitness(X, y, population, wrapper)
            
            # Track the best individual found so far
            max_fit_idx = np.argmax(fitness)
            current_best_fitness = fitness[max_fit_idx]
            if current_best_fitness > best_fitness_overall:
                best_fitness_overall = current_best_fitness
                best_chromosome_overall = population[max_fit_idx].copy()
                # Optional: log progress
                # if gen % 20 == 0:
                #     print(f"Gen {gen}: Best Fit={best_fitness_overall:.4f} (Acc={accs[max_fit_idx]:.3f}, Red={reds[max_fit_idx]:.3f})")
            
            # 3. Selection (tournament)
            new_population = []
            # Pre-generate tournament indices for speed
            candidates_indices = self.rng.integers(0, self.n_population, size=(self.n_population, self.tournament_size))
            for i in range(self.n_population):
                # Sample k individuals for the tournament
                candidates_idx = candidates_indices[i]
                winner_idx = candidates_idx[np.argmax(fitness[candidates_idx])]
                new_population.append(population[winner_idx])
            
            new_population = np.array(new_population)
            
            # 4. Crossover (uniform)
            offspring_pop = []
            # Elitism: carry over the best individual found so far
            if best_chromosome_overall is not None:
                offspring_pop.append(best_chromosome_overall)
            else:
                offspring_pop.append(population[max_fit_idx])
            
            # Fill the rest of the population
            while len(offspring_pop) < self.n_population:
                # Pick two parents at random
                p1_idx, p2_idx = self.rng.choice(self.n_population, size=2, replace=False)
                parent1 = new_population[p1_idx]
                parent2 = new_population[p2_idx]
                
                if self.rng.random() < self.crossover_rate:
                    # Uniform crossover
                    mask = self.rng.integers(0, 2, size=n_samples).astype(bool)
                    child1 = np.where(mask, parent1, parent2)
                    child2 = np.where(mask, parent2, parent1)
                    offspring_pop.append(child1)
                    if len(offspring_pop) < self.n_population:
                        offspring_pop.append(child2)
                else:
                    offspring_pop.append(parent1)
                    if len(offspring_pop) < self.n_population:
                        offspring_pop.append(parent2)
            
            population = np.array(offspring_pop)
            
            # 5. Mutation (bit flip)
            # Build the mutation mask
            mutation_mask = self.rng.random(population.shape) < self.mutation_rate
            # Flip bits where the mask is True (0 -> 1, 1 -> 0)
            # Skip the first individual (elitism)
            population[1:] = np.logical_xor(population[1:], mutation_mask[1:]).astype(int)

        # End of generations
        self.final_selection_indices_ = np.where(best_chromosome_overall == 1)[0]
        self.training_time = time.time() - start_time
        print(f"GA Training Completed: Time={self.training_time:.2f}s, Selected={len(self.final_selection_indices_)}")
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
        print(f"\n=== GA Fold {fold}/{n_folds} ===")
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
        print(f"  > Running Instance Selection (GA)...")
        selector = GeneticInstanceSelector()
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

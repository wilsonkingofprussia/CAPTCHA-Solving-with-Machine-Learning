import pickle
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import RandomizedSearchCV, PredefinedSplit
from sklearn.ensemble import RandomForestClassifier
from utilities import load_feature_data
from training_pipeline import fit_pca, transform_with_pca
import multiprocessing

# Constants
MAX_LENGTH = 6
NUM_CLASSES = 21  # 20 characters + blank ''
PCA_COMPONENTS = 96  # Number of PCA components to reduce to
MODELS_DIR = "random_forest_tuned_models"  # Directory to save tuned models

def plot_parallel_coordinates(search_results, position):
    """
    Create a parallel coordinates plot of hyperparameters vs accuracy
    
    Args:
        search_results: The cv_results_ from RandomizedSearchCV
        position (int): Position index being tuned
    """
    # Convert results to DataFrame
    results = pd.DataFrame(search_results)
    
    # Get parameter columns and accuracy
    param_cols = [col for col in results.columns if col.startswith('param_')]
    accuracy_col = 'mean_test_score'
    
    # Select top configurations for better visualization
    top_results = results.nlargest(30, accuracy_col)  # Show top 30 configurations
    
    # Prepare data for plotting
    plot_data = top_results[param_cols + [accuracy_col]].copy()
    
    # Normalize each parameter column to 0-1 range for better visualization
    normalized_data = plot_data.copy()
    
    for col in param_cols:
        col_values = plot_data[col]
        
        # Handle object (string) type parameters first
        if col_values.dtype == 'object':
            # Convert None values to string for consistent handling
            col_values = col_values.fillna('None')
            # Get numeric codes for categorical values
            codes, _ = pd.factorize(col_values)
            # Normalize the codes to 0-1 range
            if len(np.unique(codes)) > 1:
                min_code = np.min(codes)
                max_code = np.max(codes)
                normalized_codes = (codes - min_code) / (max_code - min_code)
                normalized_data[col] = normalized_codes
            else:
                normalized_data[col] = 0  # Single value case
        
        # Normalize numeric columns
        elif normalized_data[col].dtype in ['int64', 'float64']:
            # Handle None values in numeric columns
            if normalized_data[col].isna().any():
                # Replace None with NaN for numeric operations
                normalized_data[col] = normalized_data[col].fillna(-1)
            
            col_min = normalized_data[col].min()
            col_max = normalized_data[col].max()
            
            # Only normalize if there's a range
            if col_max > col_min:
                normalized_data[col] = (normalized_data[col] - col_min) / (col_max - col_min)
    
    # Keep original accuracy column
    normalized_data[accuracy_col] = plot_data[accuracy_col]
    
    # Rename columns for display
    display_cols = {}
    for col in normalized_data.columns:
        if col.startswith('param_'):
            # Create clean parameter names
            new_name = col.replace('param_', '')
            
            # Add original parameter range for reference
            if plot_data[col].dtype in ['int64', 'float64']:
                col_min = plot_data[col].min()
                col_max = plot_data[col].max()
                new_name = f"{new_name}\n({col_min}-{col_max})"
            elif plot_data[col].dtype == 'object':
                # For categorical parameters, show the unique values
                unique_vals = plot_data[col].unique()
                # Convert None/NaN to string representation for display
                unique_vals = [str(val) if val is not None else 'None' for val in unique_vals]
                # Now sort the string representations
                unique_vals = sorted(unique_vals)
                # Format nicely with limited length
                vals_str = ', '.join(unique_vals[:3])
                if len(unique_vals) > 3:
                    vals_str += '...'
                new_name = f"{new_name}\n({vals_str})"
            
            display_cols[col] = new_name
        else:
            display_cols[col] = col.replace('param_', '')
    
    normalized_data = normalized_data.rename(columns=display_cols)
    
    # Create color map based on accuracy
    norm = plt.Normalize(normalized_data[accuracy_col].min(), normalized_data[accuracy_col].max())
    
    # Sort by accuracy to make lines clearer
    normalized_data = normalized_data.sort_values(by=accuracy_col)
    
    # Create parallel coordinates plot
    fig, ax = plt.subplots(figsize=(15, 10))
    
    # Plot each configuration with color indicating accuracy
    for i, (idx, row) in enumerate(normalized_data.iterrows()):
        color = plt.cm.viridis(norm(row[accuracy_col]))
        ax.plot(range(len(normalized_data.columns)-1), 
               row.drop(accuracy_col), 
               color=color, 
               linewidth=1.5,
               alpha=0.6)
    
    # Add parameter names as x-ticks
    param_names = [col for col in normalized_data.columns if col != accuracy_col]
    ax.set_xticks(range(len(param_names)))
    ax.set_xticklabels(param_names, rotation=45, ha='right')
    ax.set_ylim(0, 1)
    
    # Add a colorbar to show accuracy scale
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label('Accuracy')
    
    # Add additional annotations
    top_accuracy = normalized_data[accuracy_col].max()
    ax.set_title(f"Hyperparameter Impact on Accuracy (Position {position+1})\nTop 30 Configurations - Best Accuracy: {top_accuracy:.4f}", pad=20)
    ax.set_ylabel("Normalized Parameter Value")
    
    # Adjust layout and save
    plt.tight_layout()
    
    # Save the plot
    plot_path = os.path.join(MODELS_DIR, f"hyperparameter_impact_pos{position}.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved hyperparameter impact plot to {plot_path}")

def tune_random_forest_classifier(train_features, train_labels, val_features, val_labels, position, cpu_threads=None):
    """
    Tune Random Forest classifier hyperparameters for a specific position
    
    Args:
        train_features (numpy.ndarray): Feature array for training
        train_labels (numpy.ndarray): Label array for training
        val_features (numpy.ndarray): Feature array for validation
        val_labels (numpy.ndarray): Label array for validation
        position (int): Position index to tune for
        cpu_threads (int, optional): Number of CPU threads to use
        
    Returns:
        RandomForestClassifier: Tuned Random Forest classifier
    """
    print(f"Tuning Random Forest classifier for position {position+1}/{MAX_LENGTH}...")
    start_time = time.time()
    
    # Base classifier
    clf = RandomForestClassifier(
        random_state=42,
        verbose=0
    )
    
    # Set the number of jobs if specified
    if cpu_threads:
        clf.set_params(n_jobs=cpu_threads)
    
    # Get position-specific labels
    train_labels_for_pos = train_labels[:, position].copy()
    val_labels_for_pos = val_labels[:, position].copy()
    
    # Check if all classes are represented in this position
    unique_classes = np.unique(train_labels_for_pos)
    print(f"Position {position+1} unique classes: {unique_classes}")
    
    # If not all classes are present, we need to add synthetic samples for missing classes
    all_classes = np.array(range(NUM_CLASSES))
    missing_classes = np.setdiff1d(all_classes, unique_classes)
    
    if len(missing_classes) > 0:
        print(f"Position {position+1} missing classes: {missing_classes}")
        
        # Create synthetic samples for missing classes
        samples_per_class = 10
        synthetic_features = np.zeros((len(missing_classes) * samples_per_class, train_features.shape[1]))
        synthetic_labels = np.array([])
        
        feature_mean = np.mean(train_features, axis=0)
        feature_std = np.std(train_features, axis=0)
        
        for i, class_label in enumerate(missing_classes):
            for j in range(samples_per_class):
                noise = np.random.normal(0, 0.1) * feature_std
                idx = i * samples_per_class + j
                synthetic_features[idx] = feature_mean + noise
                synthetic_labels = np.append(synthetic_labels, class_label)
        
        augmented_features = np.vstack([train_features, synthetic_features])
        augmented_labels = np.append(train_labels_for_pos, synthetic_labels)
        
        print(f"Added {len(synthetic_labels)} synthetic samples for missing classes")
        
        train_data = augmented_features
        train_target = augmented_labels
    else:
        train_data = train_features
        train_target = train_labels_for_pos
    
    # Hyperparameter search space for Random Forest
    # Focused on most impactful parameters for balanced performance and speed
    param_dist = {
        'n_estimators': [100, 200, 300],             # Number of trees
        'max_depth': [10, 20, 30, 40],               # Max tree depth (avoid None for better visualization)
        'min_samples_split': [2, 5, 10],             # Min samples required to split a node
        'min_samples_leaf': [1, 2, 4],               # Min samples required at a leaf node
        'max_features': ['sqrt', 'log2', 0.33]       # Number of features to consider for best split
        #'bootstrap': [True],                         # Whether to use bootstrap samples - set to True only
        #'criterion': ['gini', 'entropy']             # Function to measure quality of split
    }
    
    # Combine train and validation data for PredefinedSplit
    X_combined = np.vstack([train_data, val_features])
    y_combined = np.append(train_target, val_labels_for_pos)
    
    # Create test_fold array: -1 for train samples, 0 for validation samples
    test_fold = np.ones(X_combined.shape[0], dtype=int) * -1
    test_fold[len(train_data):] = 0
    
    # Create PredefinedSplit object
    ps = PredefinedSplit(test_fold)
    
    # Set up random search with PredefinedSplit and n_jobs=cpu_threads
    search = RandomizedSearchCV(
        clf,
        param_distributions=param_dist,
        n_iter=25,                                   # Number of parameter settings sampled
        cv=ps,                                       # Use predefined validation split instead of CV=3
        scoring='accuracy',
        random_state=42,
        verbose=2,
        n_jobs=cpu_threads                           # Use specified CPU threads for RandomizedSearchCV
    )
    
    # Fit the search
    search.fit(X_combined, y_combined)
    
    # Generate visualization
    plot_parallel_coordinates(search.cv_results_, position)
    
    # Extract the best classifier
    best_clf = search.best_estimator_
    
    # Calculate and print tuning time
    tune_time = time.time() - start_time
    print(f"Position {position+1} tuning completed in {tune_time:.2f} seconds")
    print(f"Best parameters: {search.best_params_}")
    print(f"Best score: {search.best_score_:.4f}")
    
    return best_clf

def main():
    # Create models directory if it doesn't exist
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)
    
    # Step 1: Load training data
    train_features, train_labels = load_feature_data('captcha_train_features_finetuned.pkl')
    
    # Step 2: Apply PCA for dimensionality reduction
    pca, reduced_features = fit_pca(train_features, n_components=PCA_COMPONENTS)
    
    # Step 3: Load validation data for evaluation
    val_features, val_labels = load_feature_data('captcha_val_features_finetuned.pkl')
    
    # Apply same PCA transformation to validation features
    reduced_val_features = transform_with_pca(val_features, pca)
    
    # Step 4: Determine CPU resources
    cpu_count = multiprocessing.cpu_count()
    cpu_threads = max(1, int(cpu_count * 0.75))  # Use 75% of available cores
    print(f"Using {cpu_threads} CPU threads for tuning")
    
    # Step 5: Tune and train Random Forest classifiers
    tuned_classifiers = []
    
    # Tune for each position (this can be very time-consuming)
    # Option to tune only specific positions if needed
    positions_to_tune = range(1)  
    
    for pos in positions_to_tune:
        # Tune the classifier - now passing validation features and labels
        clf = tune_random_forest_classifier(reduced_features, train_labels, reduced_val_features, val_labels, pos, cpu_threads)
        tuned_classifiers.append(clf)
        
        # Save the tuned classifier
        model_path = os.path.join(MODELS_DIR, f"random_forest_pos{pos}.pkl")
        with open(model_path, 'wb') as f:
            pickle.dump(clf, f)
"""    
    # Step 6: Evaluate on validation set data
    print("\nEvaluating tuned classifiers on validation data...")
    char_accuracy, sequence_accuracy = evaluate_classifiers(tuned_classifiers, reduced_val_features, val_labels)
    
    # Step 7: Save PCA model and metadata
    pca_path = os.path.join(MODELS_DIR, "pca_model.pkl")
    with open(pca_path, 'wb') as f:
        pickle.dump(pca, f)
    
    # Save model metadata
    metadata = {
        'char_accuracy': char_accuracy,
        'sequence_accuracy': sequence_accuracy,
        'pca_components': PCA_COMPONENTS,
        'train_samples': len(train_features),
        'test_samples': len(val_labels),
        'created_date': time.ctime(),
    }
    
    metadata_path = os.path.join(MODELS_DIR, "model_metadata.pkl")
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    
    print("Tuned models saved successfully!")
    print(f"Model performance - Character accuracy: {char_accuracy:.4f}, Sequence accuracy: {sequence_accuracy:.4f}")
"""
if __name__ == "__main__":
    main()
import multiprocessing
import numpy as np
import time
from xgboost import XGBClassifier
from training_pipeline import load_and_preprocess_data, model_training_pipeline

# constants
from utilities import MAX_LENGTH, NUM_CLASSES, PCA_COMPONENTS, CHAR_MAP, IDX_MAP
PCA_COMPONENTS = 96
MODELS_DIR = "XGBoost_models"

def train_xgboost_classifiers(Xtrn, ytrn, cpu_threads=None):
    classifiers = []
    
    # hyperparameters
    xgb_params = {
        'objective': 'multi:softmax',
        'num_class': NUM_CLASSES,
        'max_depth': 3,
        'learning_rate': 0.1,
        'n_estimators': 300,
        'subsample': 0.6,
        'colsample_bytree': 0.6,
        #'min_child_weight': 3,
        #'gamma': 0.2,
        'tree_method': 'hist',
        'verbosity': 1
    }
    
    # cpu thread configuration
    if cpu_threads:
        xgb_params['n_jobs'] = cpu_threads
    
    # train a classifier for each position
    for pos in range(MAX_LENGTH):
        start_time = time.time()

        # position-specific labels
        position_ytrn = ytrn[:, pos].copy()
        
        """
        XGBoost expects 21 classes as specified in NUM_CLASSES. However, in positions 1-5, there are only 20 classes.
        To fix this, I check if there are missing classes and if so, pad it with 5 synthetic examples.
        I don't think this will meaningfully impact accuracy.
        """
        unique_classes = np.unique(position_ytrn)
        
        all_classes = np.array(range(NUM_CLASSES))
        missing_classes = np.setdiff1d(all_classes, unique_classes)
        
        if len(missing_classes) > 0:
            samples_per_class = 5
            synthetic_features = np.zeros((len(missing_classes) * samples_per_class, Xtrn.shape[1]))
            synthetic_labels = np.array([])
            
            feature_mean = np.mean(Xtrn, axis=0)
            feature_std = np.std(Xtrn, axis=0) * 0.1
            
            for i, class_label in enumerate(missing_classes):
                for j in range(samples_per_class):
                    noise = np.random.normal(0, 1, size=feature_mean.shape) * feature_std
                    idx = i * samples_per_class + j
                    synthetic_features[idx] = feature_mean + noise
                    synthetic_labels = np.append(synthetic_labels, class_label)
            
            augmented_features = np.vstack([Xtrn, synthetic_features])
            augmented_labels = np.append(position_ytrn, synthetic_labels)
            
            train_data = augmented_features
            train_target = augmented_labels
        else:
            train_data = Xtrn
            train_target = position_ytrn
        
        # train classifier
        clf = XGBClassifier(**xgb_params)
        clf.fit(train_data, train_target)
        
        # training time
        training_time = time.time() - start_time
        print(f"Training time for position {pos+1}: {training_time:.2f} seconds")
        
        # save classifier
        classifiers.append(clf)
        
    return classifiers

def main():
    # use 75% of cpu cores
    cpu_count = multiprocessing.cpu_count()
    cpu_threads = max(1, int(cpu_count * 0.75))
    print(f"Using {cpu_threads} CPU threads for training")
    
    # load data
    Xtrn, ytrn, Xtst, ytst, original_Xtst, pca_model = load_and_preprocess_data(
        train_file='captcha_train_features_finetuned.pkl',
        test_file='captcha_test_features_finetuned.pkl',
        n_components=PCA_COMPONENTS
    )
    
    # run through the training pipeline
    classifiers, test_metrics, train_metrics = model_training_pipeline(
        Xtrn=Xtrn,
        ytrn=ytrn,
        Xtst=Xtst,
        ytst=ytst,
        pca_model=pca_model,
        train_func=train_xgboost_classifiers,
        models_dir=MODELS_DIR,
        model_prefix='xgboost',
        save_format='pickle',
        cpu_threads=cpu_threads
    )
    
if __name__ == "__main__":
    main()
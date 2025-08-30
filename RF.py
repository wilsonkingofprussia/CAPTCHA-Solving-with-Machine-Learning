import numpy as np
import time
from sklearn.ensemble import RandomForestClassifier
from training_pipeline import load_and_preprocess_data, model_training_pipeline

from utilities import MAX_LENGTH, NUM_CLASSES, PCA_COMPONENTS, CHAR_MAP, IDX_MAP
# constants
MODELS_DIR = "RF_models"
PCA_COMPONENTS = 96

def train_random_forest_classifiers(Xtrn, ytrn, cpu_threads=None, **kwargs):
    classifiers = []
    
    # for parallel processing
    n_jobs = cpu_threads if cpu_threads is not None else -1

    for pos in range(MAX_LENGTH):
        start_time = time.time()
        position_ytrn = ytrn[:, pos]
        
        # hyperparameters
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=40,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features='log2',
            bootstrap=True,
            n_jobs=n_jobs,
            random_state=42
        )
        clf.fit(Xtrn, position_ytrn)

        # training time
        training_time = time.time() - start_time
        print(f"Training time for position {pos+1}: {training_time:.2f} seconds")
        
        classifiers.append(clf)

    return classifiers

def main():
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
        train_func=train_random_forest_classifiers,
        models_dir=MODELS_DIR,
        model_prefix='rf',
        save_format='pickle',
        cpu_threads=4
    )
if __name__ == "__main__":
    main()
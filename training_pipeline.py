import pickle
import numpy as np
from sklearn.decomposition import PCA
import os
import time
import joblib
from metrics import calculate_metrics, display_metrics, show_sample_predictions
from utilities import convert_to_text, load_feature_data, MAX_LENGTH, NUM_CLASSES, PCA_COMPONENTS, CHAR_MAP, IDX_MAP

def fit_pca(features, n_components=PCA_COMPONENTS): # for training data only
    # reshape features if they're not 2D
    orig_shape = features.shape
    if len(orig_shape) > 2:
        features = features.reshape(orig_shape[0], -1)
    
    # fit PCA on training data only
    pca = PCA(n_components=n_components)
    pca.fit(features)
    
    # transform training data
    reduced_features = pca.transform(features)

    return pca, reduced_features

def transform_with_pca(features, pca_model): # for test and validation data to avoid data leak
    # reshape features if they're not 2D
    orig_shape = features.shape
    if len(orig_shape) > 2:
        features = features.reshape(orig_shape[0], -1)
    
    # transform features using pre-fitted PCA model
    reduced_features = pca_model.transform(features)
    
    return reduced_features

def predict_captcha(classifiers, pca, features):
    # apply PCA
    orig_shape = features.shape
    if len(orig_shape) > 2:
        features = features.reshape(orig_shape[0], -1)
    reduced_features = pca.transform(features)
    
    # make predictions for each position
    predictions = []
    for clf in classifiers:
        pos_predictions = clf.predict(reduced_features)
        predictions.append(pos_predictions)
    
    # convert predictions to text
    texts = convert_to_text(predictions, position_wise=True)
    
    return texts

def save_models(classifiers, pca_model, models_dir, prefix='model', 
                save_format='pickle', metadata=None):
    # create models directory
    os.makedirs(models_dir, exist_ok=True)

    # save each classifier
    for pos, clf in enumerate(classifiers):
        model_path = os.path.join(models_dir, f"{prefix}_pos{pos}.{'pkl' if save_format == 'pickle' else 'joblib'}")
        
        if save_format == 'pickle':
            with open(model_path, 'wb') as f:
                pickle.dump(clf, f)
        else:  # joblib
            joblib.dump(clf, model_path)
    
    # save PCA model
    pca_path = os.path.join(models_dir, f"pca_model.{'pkl' if save_format == 'pickle' else 'joblib'}")
    
    if save_format == 'pickle':
        with open(pca_path, 'wb') as f:
            pickle.dump(pca_model, f)
    else:  # joblib
        joblib.dump(pca_model, pca_path)
    
    # save metadata if it exists
    if metadata:
        metadata.update({
            'created_date': time.ctime(),
        })
        
        metadata_path = os.path.join(models_dir, f"model_metadata.{'pkl' if save_format == 'pickle' else 'joblib'}")
        
        if save_format == 'pickle':
            with open(metadata_path, 'wb') as f:
                pickle.dump(metadata, f)
        else:  # joblib
            joblib.dump(metadata, metadata_path)

def calculate_training_accuracy(pca, classifiers):
    # load validation data
    X_val, y_val = load_feature_data('captcha_val_features_finetuned.pkl')
    
    # apply same PCA transformation to validation features
    reduced_X_val = transform_with_pca(X_val, pca)
    
    # make predictions for each position
    predictions = []
    for clf in classifiers:
        pos_predictions = clf.predict(reduced_X_val)
        predictions.append(pos_predictions)
    
    # calculate accuracy
    metrics = calculate_metrics(predictions, y_val.T, model_type='validation')
    
    return metrics['char_level_accuracy'], metrics['sequence_level_accuracy']

def load_and_preprocess_data(train_file='captcha_train_features.pkl', 
                             test_file='captcha_test_features.pkl',
                             n_components=PCA_COMPONENTS):
    # load training data
    Xtrn, ytrn = load_feature_data(train_file)
    
    # reshape features if they're not 2D
    orig_shape = Xtrn.shape
    if len(orig_shape) > 2:
        Xtrn_reshaped = Xtrn.reshape(orig_shape[0], -1)
    else:
        Xtrn_reshaped = Xtrn
    
    # fit PCA on training data only
    pca_model, reduced_Xtrn = fit_pca(Xtrn_reshaped, n_components=n_components)
    
    # load test data
    Xtst, ytst = load_feature_data(test_file)
    
    # store the original test features
    original_Xtst = Xtst.copy()
    
    # apply same PCA transformation to test features WITHOUT fitting to test data to avoid data leak
    reduced_Xtst = transform_with_pca(Xtst, pca_model)
    
    return reduced_Xtrn, ytrn, reduced_Xtst, ytst, original_Xtst, pca_model

def model_training_pipeline(Xtrn, ytrn, Xtst, ytst, 
                           pca_model, train_func, models_dir, model_prefix, 
                           save_format='pickle', **train_kwargs):
    # train model
    classifiers = train_func(Xtrn, ytrn, **{k: v for k, v in train_kwargs.items() 
                                               if k in ['cpu_threads']})
    
    # training accuracy
    train_char_accuracy, train_sequence_accuracy = calculate_training_accuracy(
        pca_model, classifiers
    )
    
    # predictions for test data
    predictions = []
    for clf in classifiers:
        pos_predictions = clf.predict(Xtst)
        predictions.append(pos_predictions)
    
    # test metrics
    test_metrics = calculate_metrics(predictions, ytst.T, model_type=model_prefix)
    test_char_accuracy = test_metrics['char_level_accuracy']
    test_sequence_accuracy = test_metrics['sequence_level_accuracy']
    
    # print comparison table of training and testing accuracy
    char_diff = train_char_accuracy - test_char_accuracy
    seq_diff = train_sequence_accuracy - test_sequence_accuracy
    print("\nAccuracy Comparison - Training vs Test:")
    print("-" * 50)
    print(f"{'Dataset':<10} | {'Character Accuracy':<20} | {'Sequence Accuracy':<20}")
    print("-" * 50)
    print(f"{'Training':<10} | {train_char_accuracy:.4f}{' '*15} | {train_sequence_accuracy:.4f}")
    print(f"{'Test':<10} | {test_char_accuracy:.4f}{' '*15} | {test_sequence_accuracy:.4f}")
    print(f"{'Difference':<10} | {(char_diff):.4f}{' '*15} | {(seq_diff):.4f}")
    print("-" * 50)
    
    # sample predictions
    show_sample_predictions(
        predictions, 
        ytst.T, 
        num_samples=10,
        position_wise=True
    )
    
    # metadata to save
    metadata = {
        'train_char_accuracy': train_char_accuracy,
        'train_sequence_accuracy': train_sequence_accuracy,
        'test_char_accuracy': test_char_accuracy,
        'test_sequence_accuracy': test_sequence_accuracy,
        'char_accuracy_diff': char_diff,
        'sequence_accuracy_diff': seq_diff,
        'pca_components': pca_model.n_components_,
        'train_samples': len(Xtrn),
        'test_samples': len(Xtst),
    }
    
    # save model
    save_models(classifiers, pca_model, models_dir, prefix=model_prefix, 
                save_format=save_format, metadata=metadata)
    
    # return the classifier and accuracy metrics
    return classifiers, test_metrics, {'char_accuracy': train_char_accuracy, 'seq_accuracy': train_sequence_accuracy}
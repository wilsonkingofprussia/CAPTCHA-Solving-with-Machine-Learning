import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.metrics import (
    confusion_matrix, accuracy_score, roc_curve, auc,
    ConfusionMatrixDisplay, RocCurveDisplay
)
from CNN import load_cnn_model
from utilities import load_feature_data, convert_to_text, MAX_LENGTH, NUM_CLASSES, PCA_COMPONENTS, CHAR_MAP, IDX_MAP

# constants model types
MODEL_TYPES = {
    'cnn': 'CNN', 
    'xgboost': 'XGBoost', 
    'svm': 'SVM', 
    'rf': 'Random Forest'
}

def load_models(model_dir, model_type):
    # determine model type
    prefix = model_type

    # load classifiers for each position
    classifiers = []
    for pos in range(MAX_LENGTH):
        model_path = os.path.join(model_dir, f"{prefix}_pos{pos}.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        with open(model_path, 'rb') as f:
            clf = pickle.load(f)
            classifiers.append(clf)
    
    # load PCA model
    pca_path = os.path.join(model_dir, "pca_model.pkl")
    if not os.path.exists(pca_path):
        raise FileNotFoundError(f"PCA model file not found: {pca_path}")
    
    with open(pca_path, 'rb') as f:
        pca_model = pickle.load(f)
    
    # load metadata
    metadata = None
    metadata_path = os.path.join(model_dir, "model_metadata.pkl")
    if os.path.exists(metadata_path):
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
    
    if metadata:
        print(f"Model metadata: {metadata}")
    
    return classifiers, pca_model, metadata

def calculate_metrics(predictions, targets, probabilities=None, classifier_objs=None, model_type=None):
    metrics = {}
    position_wise = isinstance(predictions, list) and len(predictions) > 0 and isinstance(predictions[0], np.ndarray)
    
    # create flattened arrays for overall metrics
    if position_wise:
        # for CNN
        flat_predictions = np.concatenate(predictions)
        flat_targets = np.concatenate(targets)
    else:
        # for traditional ml models
        flat_predictions = predictions.flatten()
        flat_targets = targets.flatten()
    
    # get unique classes actually present in data
    unique_classes = np.unique(np.concatenate([flat_targets, flat_predictions]))
    
    # confusion matrix
    cm = confusion_matrix(flat_targets, flat_predictions, labels=unique_classes)
    metrics['confusion_matrix'] = cm
    metrics['cm_labels'] = [IDX_MAP.get(int(i), 'UNK') if IDX_MAP.get(int(i), '') != '' else 'BLANK' for i in unique_classes]
    
    # character-level accuracy
    if position_wise:
        char_correct = 0
        char_total = 0
        for pos in range(len(predictions)):
            char_correct += np.sum(predictions[pos] == targets[pos])
            char_total += len(targets[pos])
    else:
        char_correct = np.sum(predictions == targets)
        char_total = predictions.size
    
    char_level_accuracy = char_correct / char_total
    metrics['char_level_accuracy'] = char_level_accuracy
    
    # sequence-level accuracy
    if position_wise:
        num_samples = len(predictions[0])
        sequence_correct = 0
        for i in range(num_samples):
            if all(predictions[pos][i] == targets[pos][i] for pos in range(len(predictions))):
                sequence_correct += 1
        sequence_accuracy = sequence_correct / num_samples
    else:
        sequence_correct = 0
        for i in range(len(targets)):
            if np.array_equal(predictions[i], targets[i]):
                sequence_correct += 1
        sequence_accuracy = sequence_correct / len(targets)
    
    metrics['sequence_level_accuracy'] = sequence_accuracy
    
    # per-class metrics and ROC AUC
    tpr_per_class = {}
    fpr_per_class = {}
    roc_auc_per_class = {}
    
    for class_idx in unique_classes:
        class_idx = int(class_idx)
        class_char = IDX_MAP.get(class_idx, 'UNK')
        class_name = class_char if class_char != '' else 'BLANK'
        
        # binary representation for this class
        true_binary = flat_targets == class_idx
        pred_binary = flat_predictions == class_idx
        
        # TPR, FPR
        tp = np.sum(true_binary & pred_binary)
        fp = np.sum((~true_binary) & pred_binary)
        tn = np.sum((~true_binary) & (~pred_binary))
        fn = np.sum(true_binary & (~pred_binary))
        
        # avoid divide by zero error
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        tpr_per_class[class_name] = tpr
        fpr_per_class[class_name] = fpr
        
        # for ROC analysis
        if probabilities:
            try:
                if position_wise:
                    # CNN: get probabilities for this class from all positions
                    class_probas = []
                    
                    for pos in range(len(probabilities)):
                        # check if this class is in this position
                        pos_unique_classes = np.unique(targets[pos])
                        
                        # only include if it exists
                        if class_idx in pos_unique_classes:
                            # get probabilities for this class
                            pos_probas = probabilities[pos][:, class_idx]
                            pos_targets = targets[pos] == class_idx
                            
                            class_probas.extend(list(zip(pos_probas, pos_targets)))
                else:
                    # traditional ML models: get class probabilities using the classifiers
                    y_score = []
                    
                    for pos in range(MAX_LENGTH):
                        if classifier_objs and hasattr(classifier_objs[pos], 'classes_'):
                            # find where this class appears in classes_
                            clf_classes = classifier_objs[pos].classes_
                            try:
                                class_pos = np.where(clf_classes == class_idx)[0][0]
                                class_scores = probabilities[pos][:, class_pos]
                                y_score.extend(class_scores)
                            except IndexError:
                                # class not found
                                print(f"Error: Class {class_idx} not in classifier {pos} classes {clf_classes}")
                                y_score.extend([0.0] * probabilities[pos].shape[0])
                        else:
                            # try to use the class index directly
                            try:
                                class_scores = probabilities[pos][:, class_idx]
                                y_score.extend(class_scores)
                            except IndexError:
                                # class index out of bounds
                                print(f"Error: Class index {class_idx} out of bounds for probabilities")
                                y_score.extend([0.0] * probabilities[pos].shape[0])
                
                # calculate ROC curve with collected probabilities
                if position_wise and class_probas:
                    probs, binary_targets = zip(*class_probas)
                    fpr_curve, tpr_curve, _ = roc_curve(binary_targets, probs)
                    roc_auc_value = auc(fpr_curve, tpr_curve)
                    roc_auc_per_class[class_name] = roc_auc_value
                elif not position_wise and len(y_score) > 0:
                    fpr_curve, tpr_curve, _ = roc_curve(true_binary, y_score)
                    roc_auc_value = auc(fpr_curve, tpr_curve)
                    roc_auc_per_class[class_name] = roc_auc_value
                else:
                    roc_auc_per_class[class_name] = 0.5 # default random classifier
            
            except Exception as e:
                print(f"Error calculating ROC for class {class_name}: {e}")
                roc_auc_per_class[class_name] = 0.5 # default random classifier
    
    metrics['tpr_per_class'] = tpr_per_class
    metrics['fpr_per_class'] = fpr_per_class
    metrics['roc_auc_per_class'] = roc_auc_per_class
    
    return metrics

def display_metrics(metrics, model_type='generic'):
    model_name = MODEL_TYPES.get(model_type, model_type.upper())
    
    print(f"\n===== {model_name} Model Evaluation =====\n")
    
    # accuracy metrics
    print(f"Character-level accuracy: {metrics['char_level_accuracy']:.4f}")
    print(f"Sequence-level accuracy: {metrics['sequence_level_accuracy']:.4f}")
    
    # display confusion matrix
    plt.figure(figsize=(10, 8))
    cm_display = ConfusionMatrixDisplay(
        confusion_matrix=metrics['confusion_matrix'],
        display_labels=metrics['cm_labels']
    )
    cm_display.plot(cmap='Blues', values_format='.0f')
    plt.title(f"{model_name} Confusion Matrix (All Positions)")
    plt.tight_layout()
    plt.savefig(f"{model_type}_confusion_matrix.png")
    
    # display per-class metrics
    print("\nPer-Class Metrics:")
    print(f"{'Class':<8} {'TPR':<10} {'FPR':<10} {'ROC AUC':<10}")
    print("-" * 40)
    
    for class_name in sorted(metrics['tpr_per_class'].keys()):
        tpr = metrics['tpr_per_class'][class_name]
        fpr = metrics['fpr_per_class'][class_name]
        roc_auc = metrics['roc_auc_per_class'].get(class_name, 0.5)
        print(f"{class_name:<8} {tpr:.4f}{' '*5} {fpr:.4f}{' '*5} {roc_auc:.4f}")
    
    # create ROC curve plot for selected classes
    plt.figure(figsize=(12, 10))
    
    for class_name in sorted(metrics['roc_auc_per_class'].keys()):
        if class_name == 'BLANK':
            continue # skip blank class
        
        roc_auc = metrics['roc_auc_per_class'][class_name]
        fpr_value = metrics['fpr_per_class'][class_name]
        tpr_value = metrics['tpr_per_class'][class_name]
        
        plt.plot([0, fpr_value, 1], [0, tpr_value, 1], 
                 label=f'{class_name} (AUC = {roc_auc:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f"{model_name} ROC Curves")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{model_type}_roc_curves.png")

def show_sample_predictions(predictions, targets, filenames=None, num_samples=10, position_wise=False):
    # check number of samples available
    if position_wise:
        available_samples = len(predictions[0])
    else:
        available_samples = len(predictions)
    
    # don't sample more than available
    num_samples = min(num_samples, available_samples)
    
    # randomly select samples
    sample_indices = np.random.choice(available_samples, size=num_samples, replace=False)
    
    # get samples based on classifier type
    if position_wise:
        # CNN
        sample_predictions = [pos_preds[sample_indices] for pos_preds in predictions]
        sample_targets = [pos_targets[sample_indices] for pos_targets in targets]
    else:
        # traditional ML style model
        sample_predictions = predictions[sample_indices]
        sample_targets = targets[sample_indices]
    
    # get filenames/label
    sample_filenames = None
    if filenames:
        sample_filenames = [filenames[i] for i in sample_indices]
    
    # convert to text
    pred_texts = convert_to_text(sample_predictions, position_wise=position_wise)
    true_texts = convert_to_text(sample_targets, position_wise=position_wise)
    
    # display results
    print("\nSample Predictions:")
    if sample_filenames:
        print(f"{'Index':<5} {'Filename':<20} {'True':<8} {'Predicted':<8} {'Match':<5}")
        print("-" * 50)
    else:
        print(f"{'Index':<5} {'True':<8} {'Predicted':<8} {'Match':<5}")
        print("-" * 30)
    
    correct = 0
    for i in range(num_samples):
        is_correct = true_texts[i] == pred_texts[i]
        if is_correct:
            correct += 1
        
        match_symbol = '✓' if is_correct else '✗'
        
        if sample_filenames:
            filename = os.path.basename(sample_filenames[i])
            print(f"{i+1:<5} {filename:<20} {true_texts[i]:<8} {pred_texts[i]:<8} {match_symbol:<5}")
        else:
            print(f"{i+1:<5} {true_texts[i]:<8} {pred_texts[i]:<8} {match_symbol:<5}")
    
    print(f"\nSample accuracy: {correct / num_samples:.2f} ({correct}/{num_samples})")

# for the usual classifiers
def evaluate_ml_model(classifiers, features, labels, pca_model=None, model_type='xgboost', filenames=None):
    # apply PCA transformation if needed
    if pca_model and (len(features.shape) > 2 or features.shape[1] != pca_model.n_components_):
        orig_shape = features.shape
        if len(orig_shape) > 2:
            features = features.reshape(orig_shape[0], -1)
        features = pca_model.transform(features)
    
    # make predictions
    position_predictions = []
    position_probas = []
    
    for pos, clf in enumerate(classifiers):
        # get class predictions
        pos_predictions = clf.predict(features)
        position_predictions.append(pos_predictions)
        
        # get probability estimates
        if hasattr(clf, 'predict_proba'):
            probs = clf.predict_proba(features)
            position_probas.append(probs)
    
    # calculate metrics
    metrics = calculate_metrics(
        position_predictions, 
        labels.T, # transposed because of format 
        position_probas, 
        classifier_objs=classifiers,
        model_type=model_type
    )
    
    # display metrics
    display_metrics(metrics, model_type)
    
    # show sample predictions
    show_sample_predictions(
        position_predictions, 
        labels.T, # transposed because of format 
        filenames=filenames,
        num_samples=15,
        position_wise=True
    )
    
    return {
        'predictions': position_predictions,
        'probabilities': position_probas,
        'metrics': metrics
    }

# for CNN only
def evaluate_cnn_model(model, dataloader=None, features=None, targets=None, criterion=None):
    model.eval()
    running_loss = 0.0
    all_predictions = [[] for _ in range(MAX_LENGTH)]
    all_probabilities = [[] for _ in range(MAX_LENGTH)]
    all_targets = [[] for _ in range(MAX_LENGTH)]
    filenames = []
    
    with torch.no_grad():
        if dataloader:
            # evaluate using DataLoader
            for batch in tqdm(dataloader, desc="Evaluating CNN"):
                if len(batch) == 2:
                    images, batch_targets = batch
                elif len(batch) == 3:
                    images, batch_targets, batch_filenames = batch
                    filenames.extend(batch_filenames)
                
                images = images.to(model.device if hasattr(model, 'device') else 'cpu')
                batch_targets = batch_targets.to(model.device if hasattr(model, 'device') else 'cpu')
                
                # forward pass based on model type
                if hasattr(model, 'extract_features'):
                    outputs, _ = model(images)
                else:
                    outputs = model(images)
                
                # calculate loss
                if criterion is not None:
                    loss = 0
                    for i, output in enumerate(outputs):
                        loss += criterion(output, batch_targets[:, i])
                    running_loss += loss.item()
                
                # store predictions, probabilities, and targets
                for pos, output in enumerate(outputs):
                    # predictions
                    _, preds = torch.max(output, 1)
                    all_predictions[pos].extend(preds.cpu().numpy())
                    
                    # probabilities
                    probs = torch.nn.functional.softmax(output, dim=1)
                    all_probabilities[pos].extend(probs.cpu().numpy())
                    
                    # targets
                    all_targets[pos].extend(batch_targets[:, pos].cpu().numpy())
        
        elif features is not None and targets is not None:
            # pre-extracted features and targets
            all_predictions = features
            all_targets = targets
    
    # convert lists to numpy arrays
    all_predictions = [np.array(preds) for preds in all_predictions]
    all_probabilities = [np.array(probs) for probs in all_probabilities]
    all_targets = [np.array(targets) for targets in all_targets]
    
    # calculate metrics
    metrics = calculate_metrics(all_predictions, all_targets, all_probabilities, model_type='cnn')
    
    # display metrics
    display_metrics(metrics, 'cnn')
    
    # show sample predictions
    show_sample_predictions(
        all_predictions, 
        all_targets, 
        filenames=filenames if filenames else None,
        position_wise=True
    )
    
    results = {
        'metrics': metrics,
        'predictions': all_predictions,
        'probabilities': all_probabilities,
        'targets': all_targets
    }
    
    if criterion is not None:
        results['loss'] = running_loss / len(dataloader) if dataloader else None
    
    return results

def main():
    # user input for model type
    while True:
        model_type = input("Enter model type to evaluate (xgboost/svm/rf/cnn): ").lower()
        if model_type in ['xgboost', 'svm', 'rf', 'cnn']:
            break
        print("Invalid model type. Please enter 'xgboost', 'svm', 'rf', or 'cnn'.")
    
    # define model directory
    if model_type == 'cnn':
        model_path = "best_captcha_model.pth"
        try:
            # load model
            model = load_cnn_model(model_path)
            
            # evaluate using DataLoader
            from CNN import get_transforms, CaptchaDataset
            from torch.utils.data import DataLoader
            
            # create DataLoader
            test_dataset = CaptchaDataset(
                root_dir="dataset/test", 
                transform=get_transforms()
            )
            test_loader = DataLoader(
                test_dataset, 
                batch_size=32, 
                shuffle=False, 
                num_workers=4
            )
            
            # evaluate CNN model using DataLoader
            results = evaluate_cnn_model(model, dataloader=test_loader)
            
        except Exception as e:
            import traceback
            print(f"\nError occurred: {e}")
            print("\nDetailed traceback:")
            traceback.print_exc()
    else:
        # for traditional ML models
        if model_type == 'xgboost':
            model_dir = "XGBoost_models"
        elif model_type == 'svm':
            model_dir = "svm_models"
        else:  # rf
            model_dir = "RF_models"
        
        try:
            # load test data
            test_data_path = 'captcha_test_features_finetuned.pkl'
            test_features, test_labels = load_feature_data(test_data_path)
            
            # load models
            classifiers, pca_model, metadata = load_models(model_dir, model_type)
            
            # evaluate model
            results = evaluate_ml_model(
                classifiers, 
                test_features, 
                test_labels, 
                pca_model=pca_model,
                model_type=model_type
            )
            
        except Exception as e:
            import traceback
            print(f"\nError occurred: {e}")
            print("\nDetailed traceback:")
            traceback.print_exc()

if __name__ == "__main__":
    main()
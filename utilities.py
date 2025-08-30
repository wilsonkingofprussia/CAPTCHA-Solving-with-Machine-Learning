import pickle
import torch
"""
this file exists to prevent circular imports
"""
# constants
MAX_LENGTH = 6
NUM_CLASSES = 21
PCA_COMPONENTS = 96

# character mapping
CHAR_MAP = {
    '': 0, '0': 1, '2': 2, '4': 3, '8': 4, 'A': 5, 'D': 6, 'G': 7, 'H': 8, 'J': 9, 'K': 10,
    'M': 11, 'N': 12, 'P': 13, 'R': 14, 'S': 15, 'T': 16, 'V': 17, 'W': 18, 'X': 19, 'Y': 20
}
IDX_MAP = {v: k for k, v in CHAR_MAP.items()}

def load_feature_data(filepath='captcha_train_features.pkl'):
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    
    features = data['features']
    labels = data['labels']
    
    return features, labels

def convert_to_text(indices, position_wise=False):
    texts = []
    
    if position_wise:
        # list of arrays/tensors per position
        num_samples = len(indices[0])
        
        for i in range(num_samples):
            text = ""
            for pos in range(min(MAX_LENGTH, len(indices))):
                # for both numpy arrays and torch tensors
                if isinstance(indices[pos], torch.Tensor):
                    idx = indices[pos][i].item()
                else:
                    idx = indices[pos][i]
                char = IDX_MAP.get(idx, '')
                if char != '': # skip empty character
                    text += char
            texts.append(text)
    else:
        # 2D array with shape [samples, positions]
        for i in range(len(indices)):
            text = ""
            for pos in range(min(MAX_LENGTH, indices.shape[1] if hasattr(indices, 'shape') else len(indices[i]))):
                # for both numpy arrays and torch tensors
                if isinstance(indices, torch.Tensor):
                    idx = indices[i, pos].item()
                else:
                    idx = indices[i, pos]
                char = IDX_MAP.get(idx, '')
                if char != '': # skip empty character
                    text += char
            texts.append(text)
    
    return texts
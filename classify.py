import os
import numpy as np
from lightgbm import LGBMClassifier
from tqdm import tqdm

classes = os.listdir('features')
Xtrain = []
Ytrain = []
Xval = []
Yval = []

for d in tqdm(os.listdir('features')):
    for tag in ['train', 'val']:
        files = os.listdir(os.path.join('features', d, tag))
        
        for filename in files:
            feature = np.fromfile(os.path.join('features', d, tag, filename), dtype='float32')

            if tag == 'train':
                Xtrain.append(feature)
                Ytrain.append(classes.index(d))
            else:
                Xval.append(feature)
                Yval.append(classes.index(d))

Xtrain = np.array(Xtrain)
Ytrain = np.array(Ytrain)
Xval = np.array(Xval)
Yval = np.array(Yval)
model = LGBMClassifier(verbosity=-1)
model.fit(Xtrain, Ytrain)
print(model.score(Xval, Yval))
# import MLP
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import pandas as pd

csv = pd.load_csv("Cancer_Data.csv")

csv.head()
# np.seterr(all=None, divide=None, over=None, under=None, invalid='raise')
# # print("NAN?:", sum(np.isnan(TRAIN)))
# # print("NAN?:", sum(np.isnan(TEST)))

# X_test = TEST[:,1:] > TEST[:,1:].mean()
# item = (TEST[:,0:1].transpose()).tolist()[0]
# item = [int(i) for i in item]
# Y_test = np.eye(10)[item]

LEARNING_RATE = 0.1
NUM_EPOCHS = 50
BATCH_SIZE = 300
MAX_MAG = 1




# layers = [
#     MLP.DenseLayer(len(X_test[0]), 10),
#     MLP.ReLU(),
#     MLP.DenseLayer(10, 10),
#     MLP.ReLU(),
#     MLP.DenseLayer(10, 10),
#     MLP.ReLU(),
#     MLP.DenseLayer(10, 10),
#     MLP.ReLU(),
#     MLP.DenseLayer(10, 10),
#     MLP.Softmax()
# ]

# model = MLP.Model(layers)

# model.train(TRAIN)

# # print(model.test(X_test, Y_test))

# X_train = TRAIN[:,1:] > TRAIN[:,1:].mean()
# item = (TRAIN[:,0:1].transpose()).tolist()[0]
# item = [int(i) for i in item]
# Y_train = np.eye(10)[item]

# print(model.test(X_train, Y_train))

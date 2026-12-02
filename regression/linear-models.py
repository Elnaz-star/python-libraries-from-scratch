import numpy as np
from .metrics import mean_squared_error
def predict(X,weights,bias):
    y_pred = X@weights+bias
    return y_pred

def compute_gradients(X, y, y_pred):
    dw = (2 / X.shape[0]) * (X.T @ (y_pred - y))
    db= 

def linear_regression(X,y,learning_rate=0.001,epochs=1000):
    n_samples,n_features=X.shape
    weights = np.zeros(n_features)
    bias=np.zeros(n_samples)
    for epoch in range(epochs):
        y_pred=predict(X,weights,bias)
        l=mean_squared_error(y_pred,y)
        



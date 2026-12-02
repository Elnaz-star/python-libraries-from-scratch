import numpy as np

def mean_squared_error(y_true, y_pred):

    error=y_pred-y_true
    squared_error=error**2
    mse=squared_error.np.mean()
    return mse
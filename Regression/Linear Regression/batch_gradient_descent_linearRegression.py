import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error


# single function to preprocess the data
def preprocess_data(df) :

    #dropping the useless id column
    df = df.drop(columns = ['Id'])

    #lable encoding for the ml model
    le = LabelEncoder()
    df['Species'] = le.fit_transform(df['Species'])

    return df

def batch_gradient_descent_linear_regression(X_train, y_train, iterations, learning_rate) :

    row_num, column_num = X_train.shape

    # converting dataframes to numpy
    X_train = X_train.to_numpy()
    y_train = y_train.to_numpy().ravel()

    # making X_train design matrix by adding a column of 1s
    X_train = np.c_[np.ones((len(X_train), 1)), X_train]

    # Batch gradient descent implementation
    
    # initializing theta to 0
    theta = np.zeros(column_num + 1)

    for i in range(iterations) :

        predictions = X_train @ theta

        errors = predictions - y_train

        gradients = (2 / row_num) * (X_train.T @ errors)

        theta = theta - learning_rate * gradients

        if i % 100 == 0:
            mse = np.mean(errors ** 2)
            print(f"Iteration {i}, MSE: {mse:.6f}")

    
    return theta

def test_and_error(theta, X_test, y_test) :

    # converting dataframes to numpy
    X_test = X_test.to_numpy()
    y_test = y_test.to_numpy()

    # making X_train design matrix by adding a column of 1s
    X_test = np.c_[np.ones((len(X_test), 1)), X_test]


    # Predict on test data using your learned weights (theta)
    y_pred = X_test @ theta

    # Calculate Mean Squared Error
    mse = mean_squared_error(y_test, y_pred)

    return mse, y_pred
    


df = pd.read_csv("F:/Data Sets/Iris.csv")

# print(df.head())

df = preprocess_data(df)
# print(df.head())

# Separate features (X) and target (y)
X = df.drop(columns=['Species'])
y = df['Species']

#  Split into 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42
)

# hyperparameters
iterations = 1000
learning_rate = 0.01

theta = batch_gradient_descent_linear_regression(X_train, y_train, iterations, learning_rate)

mse, y_pred = test_and_error(theta, X_test, y_test)

print(theta, mse)










    

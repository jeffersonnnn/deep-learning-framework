from deep_learning_framework.preprocessing import DataPreprocessor

data_preprocessor = DataPreprocessor('data.csv')

data = data_preprocessor.load_data()
X_train, X_test, y_train, y_test = data_preprocessor.split_data(data)
print(X_train.head())
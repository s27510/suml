import joblib
from sklearn.datasets import load_iris

iris = load_iris()
model = joblib.load("model.joblib")

def predict(features):
    prediction = model.predict([features])[0]
    return iris.target_names[prediction]

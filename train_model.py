#Step 1
from sklearn.datasets import load_iris


iris = load_iris()
X = iris.data
y = iris.target
print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])
print("Feature names:", iris.feature_names)
print("Target names:", iris.target_names)

#Step 2
from sklearn.model_selection import train_test_split


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

#Step 3
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier


model = LogisticRegression(max_iter=200)
#model = DecisionTreeClassifier(random_state=42)
#model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# Step 4
y_pred = model.predict(X_test)

print("Actual values:   ", y_test[:10])
print("Predicted values:", y_pred[:10])

# Step 5
from sklearn.metrics import accuracy_score, confusion_matrix


accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("Test Accuracy:", accuracy)
print("Confusion Matrix:")
# print(cm)

import joblib
import os

# Step 6
joblib.dump(model, "model.joblib")

if os.path.exists("model.joblib"):
    print("Model saved successfully!")

# Step 7
loaded_model = joblib.load("model.joblib")
loaded_predictions = loaded_model.predict(X_test)
loaded_accuracy = accuracy_score(y_test, loaded_predictions)
print("Original Model Accuracy:", accuracy)
print("Loaded Model Accuracy:", loaded_accuracy)
print("Predictions identical:",
      (y_pred == loaded_predictions).all())
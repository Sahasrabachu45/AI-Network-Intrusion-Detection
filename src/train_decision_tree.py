
import pandas as pd
import joblib
import os

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load training and testing data
X_train = pd.read_csv("dataset/X_train.csv")
X_test = pd.read_csv("dataset/X_test.csv")

y_train = pd.read_csv("dataset/y_train.csv").iloc[:, 0]
y_test = pd.read_csv("dataset/y_test.csv").iloc[:, 0]

# Get original class names
df = pd.read_csv("dataset/cleaned_dataset.csv", usecols=["Label"])
class_names = sorted(df["Label"].unique())

# Create Decision Tree model
model = DecisionTreeClassifier(
    max_depth=20,
    min_samples_leaf=2,
    random_state=42
)

print("Training Decision Tree model...")

# Train the model
model.fit(X_train, y_train)

print("Training completed!")

# Make predictions
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

# Display classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
))

# Save trained model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/decision_tree_model.pkl")

print("\nDecision Tree model saved successfully!")

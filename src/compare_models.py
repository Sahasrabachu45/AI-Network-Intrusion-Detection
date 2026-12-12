
import pandas as pd
import joblib
import gc

from sklearn.metrics import accuracy_score, f1_score

# Load testing data
X_test = pd.read_csv("dataset/X_test.csv")
y_test = pd.read_csv("dataset/y_test.csv").iloc[:, 0]

results = []

# Compare Decision Tree
print("Evaluating Decision Tree...")

model = joblib.load("models/decision_tree_model.pkl")
predictions = model.predict(X_test)

results.append({
    "Model": "Decision Tree",
    "Accuracy": accuracy_score(y_test, predictions),
    "Macro F1": f1_score(y_test, predictions, average="macro", zero_division=0),
    "Weighted F1": f1_score(y_test, predictions, average="weighted", zero_division=0)
})

del model, predictions
gc.collect()

# Compare Random Forest
print("Evaluating Random Forest...")

model = joblib.load("models/random_forest_model.pkl")
predictions = model.predict(X_test)

results.append({
    "Model": "Random Forest",
    "Accuracy": accuracy_score(y_test, predictions),
    "Macro F1": f1_score(y_test, predictions, average="macro", zero_division=0),
    "Weighted F1": f1_score(y_test, predictions, average="weighted", zero_division=0)
})

del model, predictions
gc.collect()

# Display comparison
comparison = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

comparison.to_csv("dataset/model_comparison.csv", index=False)

print("\nComparison saved successfully!")

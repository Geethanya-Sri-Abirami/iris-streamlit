import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report


# Load dataset
iris = load_iris()
X, y = iris.data, iris.target


# Stratified split to keep class balance
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


# Pipeline
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('logreg', LogisticRegression(max_iter=500))
])


# Grid search for best C parameter
param_grid = {
    'logreg__C': [0.01, 0.1, 1, 10]
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(pipe, param_grid, cv=cv, n_jobs=-1)
grid.fit(X_train, y_train)


best_model = grid.best_estimator_


# Evaluate
y_pred = best_model.predict(X_test)
print("Best Parameters:", grid.best_params_)
print("Test Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=iris.target_names))


# Save pipeline and target names
joblib.dump(best_model, "iris_pipeline.pkl")
joblib.dump(iris.target_names, "target_names.pkl")
print("Model saved successfully.")





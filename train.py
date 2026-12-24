
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# 1. Load the data (ai4i2020.csv must be in this folder)
df = pd.read_csv("ai4i2020.csv")

# 2. Choose inputs and target
features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
X = df[features]
y = df["Machine failure"]

# 3. Keep 20% aside for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 4. Train. "balanced" gives the rare failures more weight
model = RandomForestClassifier(
    n_estimators=200, min_samples_leaf=3, class_weight="balanced", random_state=42
)
model.fit(X_train, y_train)

# 5. Check the results
pred = model.predict(X_test)
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred))

# 6. Save the model
joblib.dump(model, "model.joblib")


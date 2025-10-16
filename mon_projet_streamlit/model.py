import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os
# 1. Charger le dataset Iris
data_path = os.path.join("data", "iris.csv")
df = pd.read_csv(data_path)

# Séparer les features et la cible
X = df.drop("variety", axis=1)  
y = df["variety"]

# Diviser en train et test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
#  Entraîner le modèle
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Évaluer la précision
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy on test set: {accuracy:.2f}")

# Sauvegarder le modèle
model_dir = "models"
os.makedirs(model_dir, exist_ok=True)
model_path = os.path.join(model_dir, "iris_model.pkl")
joblib.dump(model, model_path)
print(f"Model saved to {model_path}")
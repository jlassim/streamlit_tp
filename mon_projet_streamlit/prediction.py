import joblib
import numpy as np
import os

#Fonction pour charger le modèle sauvegardé
def load_model(model_path=None):
    if model_path is None:
        model_path = os.path.join(os.path.dirname(__file__), "models", "iris_model.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Le modèle n'existe pas à l'emplacement : {model_path}")
    model = joblib.load(model_path)
    print("Modèle chargé avec succès !")
    return model

#Fonction pour faire une prédiction
def predict_iris(model, features):
    """
    Prend un modèle et une liste de 4 caractéristiques [sepal_length, sepal_width, petal_length, petal_width]
    Retourne la classe prédite.
    """
    # Conversion en numpy array (2D pour sklearn)
    features_array = np.array(features).reshape(1, -1)
    prediction = model.predict(features_array)
    return prediction[0]


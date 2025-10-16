import streamlit as st
import numpy as np
from prediction import load_model, predict_iris

# Charger le modèle au démarrage
model = load_model()

#Titre et description
st.title(" Prédicteur Iris")
st.write("""
Cette application permet de **prédire la variété d'une fleur Iris**
en fonction de ses caractéristiques mesurées (longueur et largeur des sépales et pétales).
""")

#Interface utilisateur : sliders pour entrer les caractéristiques
st.subheader("Entrez les caractéristiques de la fleur")

col1, col2 = st.columns(2)
with col1:
    sepal_length = st.slider("Longueur du sépale (cm)", 4.0, 8.0, 4.1)
    petal_length = st.slider("Longueur du pétale (cm)", 1.0, 7.0, 1.2)

with col2:
    sepal_width = st.slider("Largeur du sépale (cm)", 2.0, 4.5, 2.2)
    petal_width = st.slider("Largeur du pétale (cm)", 0.1, 2.5, 0.2)

# Regrouper les entrées dans une liste
features = [sepal_length, sepal_width, petal_length, petal_width]

# 3️ Bouton pour lancer la prédiction
if st.button(" Prédire la variété"):
    prediction = predict_iris(model, features)
    st.success(f"La fleur prédite est : **{prediction}**")
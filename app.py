# app.py · Application Streamlit : pré-tri d'une demande de prêt immobilier
# Lancer en local : streamlit run app.py
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Pré-tri d'une demande de prêt", page_icon="🏦")


@st.cache_resource
def charger_modele():
    return joblib.load("model.joblib")


modele = charger_modele()

st.title("🏦 Pré-tri d'une demande de prêt immobilier")
st.write("Outil d'aide pour un conseiller crédit : il estime, à partir de l'historique de demandes "
         "passées, la probabilité qu'un prêt soit accordé. **La décision finale reste humaine.**")

col1, col2 = st.columns(2)
with col1:
    revenu = st.number_input("Revenu du demandeur (unité du jeu de données)", min_value=0, max_value=100000,
                             value=4500, step=100, key="revenu")
    revenu_co = st.number_input("Revenu du co-demandeur (0 s'il n'y en a pas)", min_value=0, max_value=100000,
                                value=0, step=100, key="revenu_co")
    montant = st.number_input("Montant du prêt (en milliers)", min_value=1, max_value=1000,
                              value=120, key="montant")
    personnes = st.number_input("Personnes à charge (3 = trois ou plus)", min_value=0, max_value=3,
                                value=0, key="personnes")
with col2:
    duree = st.selectbox("Durée du prêt (mois)", [360, 180, 480, 300, 240, 84, 120, 60, 36, 12], key="duree")
    etudes = st.selectbox("Niveau d'études", ["Graduate", "Not Graduate"], key="etudes")
    independant = st.selectbox("Travailleur indépendant", ["No", "Yes"], key="independant")
    zone = st.selectbox("Zone du bien", ["Urban", "Semiurban", "Rural"], key="zone")
    historique = st.selectbox("Historique de crédit", ["Favorable", "Défavorable", "Inconnu"], key="historique")

HISTORIQUE = {"Favorable": 1.0, "Défavorable": 0.0, "Inconnu": np.nan}

if st.button("Évaluer la demande"):
    erreurs = []
    if revenu + revenu_co <= 0:
        erreurs.append("Au moins un des deux revenus doit être supérieur à 0.")
    elif montant * 1000 / duree > revenu + revenu_co:
        erreurs.append("Saisie peu réaliste : la mensualité estimée dépasse le revenu total.")

    if erreurs:
        for e in erreurs:
            st.error(e)
    else:
        if revenu + revenu_co > 81000 or montant > 700:
            st.warning("Cette demande sort de la plage des données d'entraînement (revenus jusqu'à 81 000, "
                       "prêts jusqu'à 700) : la prédiction est peu fiable.")
        client = pd.DataFrame([{
            "ApplicantIncome": revenu, "CoapplicantIncome": revenu_co, "LoanAmount": montant,
            "Loan_Amount_Term": float(duree), "Dependents": personnes, "Education": etudes,
            "Self_Employed": independant, "Property_Area": zone, "Credit_History": HISTORIQUE[historique],
        }])
        p = modele.predict_proba(client)[0, 1]
        st.metric("Probabilité que le prêt soit accordé (selon le modèle)", f"{p:.0%}")
        if p >= 0.5:
            st.success("Le modèle penche pour un accord. À confirmer par un conseiller.")
        else:
            st.info("Le modèle penche pour un refus. Ce n'est pas un refus automatique : "
                    "le dossier doit être examiné par un conseiller.")

with st.expander("Limites du modèle"):
    st.write(
        "- Appris sur environ 600 demandes d'un jeu public, qui ne représente pas la clientèle tunisienne.\n"
        "- L'historique de crédit pèse très lourd dans les décisions passées ; le modèle peut en reproduire les biais.\n"
        "- Le sexe et le statut marital ne sont pas utilisés.\n"
        "- Peu fiable pour les cas rares (durées inhabituelles, très gros montants).\n"
        "- Ne saisissez aucune donnée personnelle réelle : l'outil est une démonstration."
    )

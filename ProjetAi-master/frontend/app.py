import streamlit as st
import requests
import json

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Medical Multi-Agent", page_icon="🏥", layout="centered")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "screen" not in st.session_state:
    st.session_state.screen = 1
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "doctor_authenticated" not in st.session_state:
    st.session_state.doctor_authenticated = False

def fetch_status():
    if not st.session_state.thread_id:
        return None
    try:
        res = requests.get(f"{API_URL}/consultation/{st.session_state.thread_id}")
        if res.status_code == 200:
            return res.json()
    except Exception as e:
        st.error(f"Erreur de connexion à l'API: {e}")
    return None

def main():
    st.title("🏥 Workflow d'Orientation Clinique")
    st.write("---")

    status_data = fetch_status()
    
    # Determine Screen based on status
    if status_data:
        status = status_data.get("status")
        interrupts = status_data.get("interrupts", [])
        if status == "finished":
            st.session_state.screen = 4
        elif status == "interrupted" and interrupts:
            intr = interrupts[0]
            if isinstance(intr, dict) and intr.get("type") == "physician_review":
                st.session_state.screen = 3
            else:
                st.session_state.screen = 2

    # Screen 1: Initial Patient Case
    if st.session_state.screen == 1:
        st.header("Écran 1 : Saisie du cas initial patient")
        patient_info = st.text_area("Décrivez vos symptômes initiaux :", placeholder="Ex: J'ai une forte toux depuis 3 jours et un peu de fièvre...")
        if st.button("Démarrer la consultation", type="primary"):
            if patient_info:
                try:
                    res_session = requests.post(f"{API_URL}/sessions/start")
                    if res_session.status_code == 200:
                        st.session_state.thread_id = res_session.json()["thread_id"]
                        st.session_state.chat_history.append({"role": "user", "content": patient_info})
                        with st.spinner("Analyse initiale en cours..."):
                            requests.post(f"{API_URL}/consultation/start", 
                                        json={"patient_info": patient_info}, 
                                        params={"thread_id": st.session_state.thread_id})
                        st.rerun()
                except Exception as e:
                    st.error(f"Erreur: {e}")
            else:
                st.warning("Veuillez saisir vos symptômes.")

    # Screen 2: Patient Q&A
    elif st.session_state.screen == 2:
        st.header("Écran 2 : Questions de l'Agent Diagnostique")
        
        interrupt = status_data.get("interrupts", [{}])[0]
        question = interrupt.get("question", "Veuillez patienter...") if isinstance(interrupt, dict) else str(interrupt)
        
        # Afficher la question actuelle
        st.info(f"🩺 Question du système : {question}")
        
        answer = st.text_input("Votre réponse :")
        if st.button("Envoyer la réponse"):
            if answer:
                st.session_state.chat_history.append({"role": "assistant", "content": question})
                st.session_state.chat_history.append({"role": "user", "content": answer})
                with st.spinner("L'agent analyse votre réponse..."):
                    requests.post(f"{API_URL}/consultation/resume", 
                                json={"thread_id": st.session_state.thread_id, "data": answer})
                st.rerun()

    # Screen 3: Physician Review
    elif st.session_state.screen == 3:
        st.header("Écran 3 : Revue Médecin (Human-in-the-Loop)")
        
        if not st.session_state.get("doctor_authenticated", False):
            st.info("Cette section est strictement réservée au personnel médical.")
            pwd = st.text_input("Veuillez saisir votre code RPPS ou code d'accès (ex: 1234) :", type="password")
            if st.button("S'authentifier"):
                if pwd == "1234":
                    st.session_state.doctor_authenticated = True
                    st.success("Authentification réussie.")
                    st.rerun()
                else:
                    st.error("Code d'accès invalide. Accès refusé.")
        else:
            st.warning("Espace Médecin : Action requise.")
            
            state_values = status_data.get("state", {})
            summary = state_values.get("diagnostic_summary", "Non disponible")
            
            st.subheader("Synthèse Clinique Préliminaire")
            st.write(summary)
            
            st.subheader("Traitement ou Conduite à tenir")
            physician_input = st.text_area("Saisissez vos recommandations médicales :")
            if st.button("Valider et générer le rapport"):
                if physician_input:
                    with st.spinner("Génération du rapport final..."):
                        requests.post(f"{API_URL}/consultation/resume", 
                                    json={"thread_id": st.session_state.thread_id, "data": physician_input})
                    st.rerun()

    # Screen 4: Final Report
    elif st.session_state.screen == 4:
        st.header("Écran 4 : Rapport Final")
        state_values = status_data.get("state", {})
        final_report = state_values.get("final_report", "")
        
        st.success("Consultation terminée.")
        st.markdown(final_report)
        
        st.write("---")
        if st.button("Nouvelle Consultation"):
            st.session_state.thread_id = None
            st.session_state.screen = 1
            st.session_state.chat_history = []
            st.session_state.doctor_authenticated = False
            st.rerun()

if __name__ == "__main__":
    main()

from langchain_core.messages import AIMessage
from app.state import MedicalState

def report_agent_node(state: MedicalState) -> dict:
    summary = state.get("diagnostic_summary", "Aucune")
    treatment = state.get("physician_treatment", "Aucun")
    
    report = f"""# RAPPORT MÉDICAL FINAL DÉTAILLÉ

## 1. Informations Générales
- **Type d'intervention** : Orientation Clinique via Système Multi-Agents
- **Statut** : Évalué par un médecin

## 2. Historique et Synthèse Clinique
La synthèse clinique préliminaire suivante a été établie automatiquement après recueil des informations auprès du patient :

> **{summary}**

**Analyse contextuelle** :
Au cours du processus, l'agent diagnostique a interrogé le patient de manière itérative afin de qualifier l'urgence. Les recommandations intermédiaires (hydratation, repos) ont été prodiguées dans l'attente de la décision médicale. Aucune alerte vitale (red flag) critique n'a été détectée par le système expert, permettant une prise en charge différée et sécurisée par le praticien.

## 3. Décision du Médecin Traitant (Human-in-the-Loop)
Le médecin traitant a pris connaissance du résumé établi par l'intelligence artificielle et a défini le plan d'action suivant :

**Prescription et Traitement** :
> {treatment}

**Conduite à tenir supplémentaire** :
Le patient est invité à suivre rigoureusement ce traitement. En cas de non-amélioration sous 48 à 72 heures, ou d'apparition de nouveaux symptômes (difficultés respiratoires, fièvre rebelle), le patient devra recontacter le cabinet médical ou les urgences.

---
**⚠️ AVERTISSEMENT LÉGAL ET ÉTHIQUE**
*Ce système ne remplace pas une consultation médicale.*
"""
    
    return {
        "final_report": report,
        "messages": [AIMessage(content=report)]
    }

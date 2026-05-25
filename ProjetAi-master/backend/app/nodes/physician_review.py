from langgraph.types import interrupt
from langchain_core.messages import AIMessage
from app.state import MedicalState

def physician_review_node(state: MedicalState) -> dict:
    """Pause the graph and wait for the physician to provide a treatment plan."""
    summary = state.get("diagnostic_summary", "Aucune synthèse disponible.")
    
    # Interrupt execution and send data to the frontend
    treatment = interrupt({
        "type": "physician_review",
        "diagnostic_summary": summary
    })
    
    message = AIMessage(content=f"Traitement recommandé par le médecin : {treatment}")
    return {
        "physician_treatment": treatment,
        "messages": [message]
    }

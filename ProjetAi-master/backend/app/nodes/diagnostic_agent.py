from langchain_core.messages import AIMessage, ToolMessage
from app.state import MedicalState
from app.tools.patient_tools import ask_patient

def diagnostic_agent_node(state: MedicalState) -> dict:
    messages = state.get("messages", [])
    
    # Check how many times we asked
    question_count = sum(1 for m in messages if isinstance(m, ToolMessage) and getattr(m, "name", "") == "ask_patient")
    
    # If less than 5, ask a question
    if question_count < 5:
        # We simulate the LLM choosing to call a tool
        questions = [
            "Quelle est votre température exacte ?",
            "Avez-vous des difficultés respiratoires ?",
            "Depuis combien de temps avez-vous ces symptômes ?",
            "Avez-vous d'autres problèmes de santé connus ?",
            "Avez-vous été en contact avec des personnes malades ?"
        ]
        q = questions[question_count]
        
        # In LangGraph 0.1/0.2, tools are called by AIMessage with tool_calls
        tool_call = {
            "name": "ask_patient",
            "args": {"question": q},
            "id": f"call_{question_count}"
        }
        msg = AIMessage(content="", tool_calls=[tool_call])
        return {"messages": [msg]}
    else:
        # We reached 5 questions, now we generate the summary
        summary = "Le patient présente une toux sèche avec fièvre. Pas de difficultés respiratoires majeures."
        msg = AIMessage(content=f"Voici la synthèse: {summary}\n\nRecommandation: Repos et hydratation.")
        return {
            "messages": [msg],
            "diagnostic_summary": summary,
            "interim_care": "Repos et hydratation"
        }

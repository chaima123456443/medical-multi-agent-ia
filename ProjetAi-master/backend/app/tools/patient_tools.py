from langchain_core.tools import tool
from langgraph.types import interrupt

@tool
def ask_patient(question: str) -> str:
    """Use this tool to ask a question to the patient.
    It will pause execution and wait for the patient's answer.
    """
    # Pause and return the question to the client
    answer = interrupt({"type": "ask_patient", "question": question})
    return answer

@tool
def recommend_interim_care(recommendation: str) -> str:
    """Use this tool to provide an interim medical recommendation (e.g., rest, hydration).
    This does not replace a doctor's advice.
    """
    # We just return it so the agent knows it has been recorded
    # We can also use interrupt here if we want to show it, but the state will hold it anyway.
    return f"Recommendation recorded: {recommendation}"

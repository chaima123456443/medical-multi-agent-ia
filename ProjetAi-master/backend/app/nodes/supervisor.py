from typing import Literal
from app.state import MedicalState
from pydantic import BaseModel

def supervisor_node(state: MedicalState) -> dict:
    diagnostic_ready = bool(state.get('diagnostic_summary'))
    physician_ready = bool(state.get('physician_treatment'))
    report_ready = bool(state.get('final_report'))
    
    if not diagnostic_ready:
        return {"next": "diagnostic_agent"}
    elif not physician_ready:
        return {"next": "physician_review"}
    elif not report_ready:
        return {"next": "report_agent"}
    else:
        return {"next": "FINISH"}

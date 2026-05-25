from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from uuid import uuid4
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from app.graph import graph

app = FastAPI(title="Medical Multi-Agent API")

class StartConsultationRequest(BaseModel):
    patient_info: str

class ResumeConsultationRequest(BaseModel):
    thread_id: str
    data: str

@app.post("/sessions/start")
def create_session():
    return {"thread_id": str(uuid4())}

@app.post("/consultation/start")
def start_consultation(req: StartConsultationRequest, thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {"messages": [HumanMessage(content=req.patient_info)]}
    
    try:
        # We run the graph. It will pause on the first interrupt (e.g., ask_patient)
        graph.invoke(initial_state, config=config)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
    return get_consultation_status(thread_id)

@app.post("/consultation/resume")
def resume_consultation(req: ResumeConsultationRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    
    state = graph.get_state(config)
    if not state.tasks or not state.tasks[0].interrupts:
        raise HTTPException(status_code=400, detail="Graph is not interrupted or does not exist")
        
    try:
        graph.invoke(Command(resume=req.data), config=config)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
    return get_consultation_status(req.thread_id)

@app.get("/consultation/{thread_id}")
def get_consultation_status(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    state = graph.get_state(config)
    
    if not state.values:
        raise HTTPException(status_code=404, detail="Consultation not found")
        
    interrupts = []
    if state.tasks and state.tasks[0].interrupts:
        # In LangGraph > 0.2.14, interrupts are often named tuples or dicts
        # we extract the value
        for i in state.tasks[0].interrupts:
            if hasattr(i, 'value'):
                interrupts.append(i.value)
            else:
                interrupts.append(i)
                
    # Prepare a safe serialization of the state
    safe_state = {
        "diagnostic_summary": state.values.get("diagnostic_summary"),
        "interim_care": state.values.get("interim_care"),
        "physician_treatment": state.values.get("physician_treatment"),
        "final_report": state.values.get("final_report"),
        "messages_count": len(state.values.get("messages", []))
    }
        
    return {
        "status": "interrupted" if interrupts else "finished" if not state.next else "running",
        "interrupts": interrupts,
        "state": safe_state
    }

@app.get("/consultation/{thread_id}/report")
def get_report(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    state = graph.get_state(config)
    
    if not state.values or "final_report" not in state.values:
        raise HTTPException(status_code=404, detail="Report not generated yet")
        
    return {"report": state.values["final_report"]}

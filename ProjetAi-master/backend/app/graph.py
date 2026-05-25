from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from app.state import MedicalState
from app.nodes.supervisor import supervisor_node
from app.nodes.diagnostic_agent import diagnostic_agent_node
from app.nodes.physician_review import physician_review_node
from app.nodes.report_agent import report_agent_node
from app.tools.patient_tools import ask_patient, recommend_interim_care
from app.tools.mcp_client import mcp_search_guidelines
from langgraph.checkpoint.memory import MemorySaver

def create_graph():
    builder = StateGraph(MedicalState)
    
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("diagnostic_agent", diagnostic_agent_node)
    
    tools = [ask_patient, recommend_interim_care, mcp_search_guidelines]
    builder.add_node("tools", ToolNode(tools))
    
    builder.add_node("physician_review", physician_review_node)
    builder.add_node("report_agent", report_agent_node)
    
    builder.add_edge(START, "supervisor")
    
    builder.add_conditional_edges(
        "supervisor", 
        lambda state: state["next"], 
        {
            "diagnostic_agent": "diagnostic_agent", 
            "physician_review": "physician_review", 
            "report_agent": "report_agent", 
            "FINISH": END
        }
    )
    
    def route_tools(state: MedicalState):
        messages = state.get("messages", [])
        if messages and hasattr(messages[-1], "tool_calls") and messages[-1].tool_calls:
            return "tools"
        return "supervisor"
        
    builder.add_conditional_edges("diagnostic_agent", route_tools, ["tools", "supervisor"])
    
    builder.add_edge("tools", "diagnostic_agent")
    builder.add_edge("physician_review", "supervisor")
    builder.add_edge("report_agent", "supervisor")
    
    checkpointer = MemorySaver()
    graph = builder.compile(checkpointer=checkpointer)
    return graph

graph = create_graph()

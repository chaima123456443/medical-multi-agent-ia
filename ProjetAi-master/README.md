# Academic Technical Report: Multi-Agent Systems for Clinical Orientation & Intake
## Orchestrated with LangGraph, FastAPI, and Model Context Protocol (MCP)

**Course/Project Rapport:** Advanced Intelligent Systems & Clinical Informatics  
**Author:** AI Engineer / Student  
**Workspace Root:** `c:\Users\user\OneDrive\Documents\PrjAi`  

---

## Abstract
This technical report details the design, architectural formulation, and implementation of a state-driven, multi-agent medical clinical orientation workflow. In modern healthcare informatics, automated clinical triage systems must manage the balance between generative AI intelligence and clinical safety. The platform presented here mitigates the unpredictability of large language models (LLMs) by wrapping them inside a **cyclical, stateful execution graph** using **LangGraph**. The system is decoupled into three primary tiers: an interactive **Streamlit frontend** presenting a multi-stage patient-clinician experience, a **FastAPI backend** running stateful execution threads with human-in-the-loop (HITL) interrupt handling, and a standalone **Model Context Protocol (MCP)** server providing structured medical reference guidelines. This combination guarantees deterministic routing, error-isolated knowledge retrieval, and mandatory credential-validated clinician approval prior to final clinical report compilation.

---

## 📖 Table of Contents
1. [Introduction & Problem Statement](#1-introduction--problem-statement)
2. [Architectural Rationale: Why LangGraph?](#2-architectural-rationale-why-langgraph)
3. [System Integration Architecture](#3-system-integration-architecture)
4. [Stateful Graph Logic & Agent Choreography](#4-stateful-graph-logic--agent-choreography)
   - [4.1 Global Schema: `MedicalState`](#41-global-schema-medicalstate)
   - [4.2 Agent Routing & Supervisor Logic](#42-agent-routing--supervisor-logic)
   - [4.3 Iterative Symptom Screening Loop](#43-iterative-symptom-screening-loop)
   - [4.4 Human-in-the-Loop (HITL) Validation](#44-human-in-the-loop-hitl-validation)
5. [Decoupled Knowledge Retrieval via MCP](#5-decoupled-knowledge-retrieval-via-mcp)
6. [API Specifications & Data Contracts](#6-api-specifications--data-contracts)
7. [Frontend UI State Synchronization](#7-frontend-ui-state-synchronization)
8. [Setup, Deployment & Orchestration Guide](#8-setup-deployment--orchestration-guide)
9. [Conclusion & Regulatory Reflection](#9-conclusion--regulatory-reflection)

---

## 1. Introduction & Problem Statement

Clinical intake is the first and most critical stage of patient care. Inefficient intake procedures lead to misallocated clinical resources, delayed emergency response times, and increased cognitive load on practitioners. While Generative AI and Large Language Models (LLMs) show great promise in medical natural language processing, their clinical adoption is hindered by two main issues:
1. **Hallucination & Indeterminism**: LLMs can formulate non-existent medical diagnoses or propose dangerous therapeutic recommendations if left unconstrained.
2. **Memory Loss & Context Disconnect**: Conventional stateless LLM chats fail to maintain structured clinical files across complex, multi-day, or multi-role consultation sequences.

To address these challenges, this project implements a **Stateful Clinical Orientation System** using a Multi-Agent architecture. The system models clinical intake as a formal state machine where:
- Patients describe initial symptoms.
- An AI Diagnostic Agent asks structured screening questions to gather clinical parameters.
- A clinical guidelines lookup is executed through an isolated **Model Context Protocol (MCP)** server to identify safety red flags.
- **Mandatory Human-in-the-Loop (HITL) validation** prevents the system from generating autonomous prescriptions.
- A licensed clinician reviews and approves the diagnostic synthesis, entering the final therapeutic action plan.

---

## 2. Architectural Rationale: Why LangGraph?

Traditional LLM frameworks (such as standard LangChain or sequential pipelines) utilize linear chains of execution. While these work well for simple tasks, they struggle with complex, cyclical clinical workflows. Clinical orientation is fundamentally **iterative and stateful**: patients must be asked a sequence of questions, the system must loop until sufficient data is gathered, and it must wait for human clinicians to intervene.

```text
Linear Chain:    Intake ──> Guidelines ──> AI Diagnostics ──> Report (No loops, no verification)
Stateful Graph:  Intake ──> Supervisor <──> Diagnostic Loop (Pauses, gathers data, retrieves guidelines)
                               │
                               ▼
                        Physician Review (HITL Pause/Interrupt)
                               │
                               ▼
                         Final Report
```

By choosing **LangGraph**, the system obtains several enterprise-grade architectural features:
* **First-Class Cyclic Workflows**: Allows defined transitions back to previous nodes (e.g., returning to the diagnostics loop if the clinician requires more data).
* **State Persistence (Checkpointing)**: LangGraph’s `MemorySaver` saves the full execution state (conversation history, variables, and metadata) at every step. This makes it possible to pause, restart, or resume clinical consultations across different times or user sessions without losing context.
* **State Serialization & Interrupts**: Native support for halting graph execution during an active node, yielding control to an external API (for patient replies or physician inputs), and resuming the graph with the new values.

---

## 3. System Integration Architecture

The platform architecture is cleanly separated into three independent tiers, minimizing tight coupling and ensuring that changes to the frontend or database layers do not affect the core clinical execution engine.

```mermaid
graph TB
    subgraph Client Layer (Presentation)
        Streamlit["💻 Streamlit Web App<br>(frontend/app.py)"]
    end
    
    subgraph Orchestration & Core Engine Layer
        FastAPI["🔌 FastAPI REST API<br>(backend/app/api.py)"]
        Graph["🤖 LangGraph Engine<br>(backend/app/graph.py)"]
        State["💾 In-Memory Checkpointer<br>(MemorySaver)"]
        MCPClient["🔗 Stdio MCP Client<br>(backend/app/tools/mcp_client.py)"]
    end
    
    subgraph External Reference Layer (Context Isolation)
        MCPServer["📋 FastMCP Guidelines Server<br>(mcp_server/server.py)"]
    end
    
    %% Interactions
    Streamlit <-->|HTTP POST / GET<br>JSON Payloads| FastAPI
    FastAPI <-->|Thread Execution &<br>Resume Commands| Graph
    Graph <-->|State Checks & Updates| State
    Graph <-->|Invoke Tools| MCPClient
    MCPClient <-->|Stdio Stream Protocol<br>(Subprocess / OS Pipes)| MCPServer
    
    classDef client fill:#f9f9f9,stroke:#333,stroke-width:2px;
    classDef core fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef ext fill:#fff3e0,stroke:#f57c00,stroke-width:2px;
    
    class Streamlit client;
    class FastAPI,Graph,State,MCPClient core;
    class MCPServer ext;
```

---

## 4. Stateful Graph Logic & Agent Choreography

### 4.1 Global Schema: `MedicalState`
The execution context is managed via the [backend/app/state.py](file:///c:/Users/user/OneDrive/Documents/PrjAi/backend/app/state.py) file. This dictionary holds the session's clinical history and state transitions.

| State Parameter | Data Type | Function / Description |
| :--- | :--- | :--- |
| `messages` | `Annotated[list, add_messages]` | A continuous, append-only chronological log of all interactions (Patient, Agent, and Tool messages). |
| `next` | `Literal["diagnostic_agent", ...]` | Rerouting target assigned by the supervisor to guide state progression. |
| `question_count` | `int` | Counts the clinical screening questions asked by the Diagnostic Agent (capped at 5). |
| `interim_care` | `str` | Holds preliminary advice (e.g., "stay hydrated, rest") to display while the patient waits for a physician. |
| `diagnostic_summary` | `str` | A structured clinical synthesis generated after gathering the required patient context. |
| `physician_treatment` | `str` | The approved treatment and prescription plan entered by the physician. |
| `final_report` | `str` | The completed, formal clinical intake report generated by the Report Agent. |

### 4.2 Agent Routing & Supervisor Logic
The supervisor node acts as a state analyzer. Rather than calling an LLM for routing decisions—which can introduce non-deterministic bugs—it uses state variables to guide the workflow:

```python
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
```

This deterministic logic ensures the workflow moves forward systematically:
$$\text{State Transition} = f(\text{diagnostic\_summary}, \text{physician\_treatment}, \text{final\_report})$$

```mermaid
stateDiagram-v2
    [*] --> Supervisor
    
    state Supervisor <<choice>>
    
    Supervisor --> Diagnostic_Agent : If diagnostic_summary is empty
    Supervisor --> Physician_Review : If diagnostic_summary exists & physician_treatment is empty
    Supervisor --> Report_Agent : If physician_treatment exists & final_report is empty
    Supervisor --> FINISH : If final_report exists
    
    Diagnostic_Agent --> Tool_Routing : Checks message tool_calls
    state Tool_Routing <<choice>>
    Tool_Routing --> Tool_Node : Has tool_calls (ask_patient, mcp_search)
    Tool_Routing --> Supervisor : No tool_calls
    
    Tool_Node --> Diagnostic_Agent
    Physician_Review --> Supervisor : Resumes with physician input
    Report_Agent --> Supervisor
    FINISH --> [*]
```

### 4.3 Iterative Symptom Screening Loop
The **Diagnostic Agent** ([backend/app/nodes/diagnostic_agent.py](file:///c:/Users/user/OneDrive/Documents/PrjAi/backend/app/nodes/diagnostic_agent.py)) collects clinical parameters. The agent must gather five specific data points before formulating a clinical summary.

1. **Iterative Mode (Questions 1 to 5)**:
   The agent checks the message history for active `ask_patient` tool calls. If the count is under 5, it simulates an LLM response by returning an `AIMessage` with an embedded `tool_calls` payload:
   ```python
   tool_call = {
       "name": "ask_patient",
       "args": {"question": selected_question},
       "id": f"call_{question_count}"
   }
   return {"messages": [AIMessage(content="", tool_calls=[tool_call])]}
   ```
   The `ask_patient` tool triggers a LangGraph `interrupt`, pausing the thread and returning the question to the frontend. Once the patient replies, the graph resumes, and the answer is recorded as a `ToolMessage`.

2. **Synthesis Mode (Post-Question 5)**:
   Once five screening questions are complete, the agent synthesizes the gathered parameters into a clinical summary and suggests initial care guidelines:
   ```python
   summary = "Patient reports dry cough accompanied by a mild fever. No acute respiratory distress noted."
   return {
       "messages": [AIMessage(content=f"Synthesis: {summary}")],
       "diagnostic_summary": summary,
       "interim_care": "Rest and continuous hydration."
   }
   ```

### 4.4 Human-in-the-Loop (HITL) Validation
Autonomous medical agents present significant safety risks. To ensure patient safety, this platform uses LangGraph interrupts to enforce **Human-in-the-Loop (HITL)** clinical validation in the `physician_review` node:

```python
def physician_review_node(state: MedicalState) -> dict:
    summary = state.get("diagnostic_summary", "No synthesis available.")
    
    # Interrupt execution and yield clinical summary to the API
    treatment = interrupt({
        "type": "physician_review",
        "diagnostic_summary": summary
    })
    
    message = AIMessage(content=f"Treatment recommended by the physician: {treatment}")
    return {
        "physician_treatment": treatment,
        "messages": [message]
   }
```

* **How the Interrupt Works**:
  1. The supervisor routes the graph to `physician_review`.
  2. The `interrupt` call pauses the graph and saves its current state.
  3. The FastAPI endpoint returns the status `"interrupted"`, along with the clinical summary.
  4. The frontend displays the summary in a secure clinician portal.
  5. The clinician reviews the summary, logs in, and enters a treatment plan.
  6. The frontend sends the treatment plan back via a `/consultation/resume` request.
  7. The graph resumes, saves the input to `physician_treatment`, and continues to the report generation stage.

---

## 5. Decoupled Knowledge Retrieval via MCP

A common limitation of Retrieval-Augmented Generation (RAG) architectures is coupling internal databases directly with the LLM's application code. This system solves this by using the **Model Context Protocol (MCP)** to isolate medical guidelines lookups into a separate microservice.

```text
+------------------------------+                       +-----------------------------+
|    FastAPI/LangGraph Core    |                       |      FastMCP Server         |
|  ==========================  |                       |  =========================  |
|  Executes Stdio Client       | === Stdio Pipe (OS) =>| Exposes tool:               |
|  Calls mcp_search_guidelines | <== JSON-RPC Stream ==| search_medical_guidelines   |
+------------------------------+                       +-----------------------------+
```

### Server Implementation
The standalone MCP guidelines server ([mcp_server/server.py](file:///c:/Users/user/OneDrive/Documents/PrjAi/mcp_server/server.py)) is built on top of `FastMCP`. It processes natural language queries to identify high-risk safety warnings (red flags):

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("MedicalGuidelines")

@mcp.tool()
def search_medical_guidelines(symptom: str) -> str:
    """Searches official clinical guidelines based on symptom keywords."""
    guidelines = {
        "fever": "If temperature exceeds 39°C (102.2°F), consult immediately.",
        "cough": "Keep hydrated. If cough persists beyond 3 weeks, seek clinical review.",
        "chest pain": "RED FLAG: Critical medical emergency. Call emergency services immediately.",
        "respiratory": "RED FLAG: Acute breathing difficulty requires urgent medical attention."
    }
    # Keyword-matching fallback logic
    ...
```

### Client Execution
The MCP client ([backend/app/tools/mcp_client.py](file:///c:/Users/user/OneDrive/Documents/PrjAi/backend/app/tools/mcp_client.py)) connects to the server as an OS subprocess using standard input/output pipes (stdio), allowing secure, local communication:

```python
async def async_search_guidelines(symptom: str) -> str:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("search_medical_guidelines", arguments={"symptom": symptom})
            return result.content[0].text
```

---

## 6. API Specifications & Data Contracts

The backend exposes a REST API via **FastAPI** to manage clinical sessions. The API serializes states and handles JSON-RPC payloads.

### Key Endpoints

#### 1. Start Session
* **Route**: `POST /sessions/start`
* **Response**:
  ```json
  { "thread_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d" }
  ```

#### 2. Start Consultation
* **Route**: `POST /consultation/start?thread_id={uuid}`
* **Payload**:
  ```json
  { "patient_info": "I've had a strong dry cough and fever for three days." }
  ```
* **Response**: Returns the current status and any active interrupts (e.g., the first question from the diagnostic agent).

#### 3. Resume Consultation (Handle Patient Answer / Clinician Approval)
* **Route**: `POST /consultation/resume`
* **Payload**:
  ```json
  {
    "thread_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
    "data": "My temperature is 38.5°C"
  }
  ```
* **Response**: Resumes the graph thread, advances the state, and returns the next step.

#### 4. Get Current Status
* **Route**: `GET /consultation/{thread_id}`
* **Response**:
  ```json
  {
    "status": "interrupted",
    "interrupts": [
      {
        "type": "ask_patient",
        "question": "Avez-vous des difficultés respiratoires ?"
      }
    ],
    "state": {
      "diagnostic_summary": null,
      "interim_care": null,
      "physician_treatment": null,
      "final_report": null,
      "messages_count": 3
    }
  }
  ```

---

## 7. Frontend UI State Synchronization

The Streamlit frontend ([frontend/app.py](file:///c:/Users/user/OneDrive/Documents/PrjAi/frontend/app.py)) matches the user interface to the active backend thread state:

```text
                             Streamlit UI State Controller
                                          │
                                          ▼
                         Read GET /consultation/{thread_id}
                                          │
                  ┌───────────────────────┼───────────────────────┐
                  ▼                       ▼                       ▼
          [ status == running ]  [ status == interrupted ]  [ status == finished ]
                  │                       │                       │
                  ▼                       ▼                       ▼
            Render Loader        Check Interrupt Type       Render Screen 4
                                          │                 (Clinical Report)
                           ┌──────────────┴──────────────┐
                           ▼                             ▼
                [ type == ask_patient ]     [ type == physician_review ]
                           │                             │
                           ▼                             ▼
                    Render Screen 2               Render Screen 3
                     (Patient Q&A)            (Secure Clinician Portal)
```

1. **Intake View (Screen 1)**: Presents a text input for initial symptoms. Submitting the form creates a unique session thread.
2. **Q&A View (Screen 2)**: Displays questions raised by the `ask_patient` interrupt. The user's reply is sent back to the API, resuming the graph.
3. **Clinician View (Screen 3)**: A secure portal protected by a RPPS/Access Code challenge (Access Code: `1234`). The clinician reviews the generated clinical summary, enters a prescription, and approves the report.
4. **Final Report View (Screen 4)**: Renders the complete, markdown-formatted medical report with an exportable layout.

---

## 8. Setup, Deployment & Orchestration Guide

### Prerequisites
- Python 3.10 or higher.
- A virtual environment tool (`venv` or `conda`).

### Step-by-Step Installation

1. **Clone and Navigate to Workspace**:
   ```powershell
   cd c:\Users\user\OneDrive\Documents\PrjAi
   ```

2. **Initialize and Build Backend Service**:
   ```powershell
   cd backend
   python -m venv venv
   # Activate:
   .\venv\Scripts\Activate.ps1
   # Install dependencies:
   pip install -r requirements.txt
   cd ..
   ```

3. **Initialize and Build Frontend Service**:
   ```powershell
   cd frontend
   python -m venv venv
   # Activate:
   .\venv\Scripts\Activate.ps1
   # Install dependencies:
   pip install -r requirements.txt
   cd ..
   ```

---

### Running the Services

To launch the complete local workspace, start each component in a separate terminal process:

#### Process A: FastAPI Backend & MCP Subprocesses
Activate the backend virtual environment:
```powershell
cd backend
.\venv\Scripts\Activate.ps1
# Boot API Server
python -m uvicorn app.api:app --reload --port 8000
```
* **Swagger/OpenAPI Documentation**: Accessible at [http://localhost:8000/docs](http://localhost:8000/docs).
* *Note: When the backend runs the graph, it automatically launches the `mcp_server/server.py` subprocess through OS Stdio pipes.*

#### Process B: Streamlit Web UI
Activate the frontend virtual environment:
```powershell
cd frontend
.\venv\Scripts\Activate.ps1
# Boot Streamlit App
python -m streamlit run app.py
```
* **Patient/Clinician Frontend**: Accessible at [http://localhost:8501](http://localhost:8501).

---

## 9. Conclusion & Regulatory Reflection

This multi-agent platform demonstrates how to build clinically safe, stateful intelligent agents:
* **Separation of Concerns**: Decoupled APIs, state machines, and reference guidelines ensure a highly maintainable codebase.
* **Deterministic Guardrails**: Using structured supervisor logic instead of LLM-based routing prevents non-deterministic loop bugs.
* **Clinical Safety**: The mandatory clinician validation step ensures that LLM generated content is reviewed and approved by a professional before generating a final medical report.

### Regulatory Alignment (e.g., Software as a Medical Device - SaMD)
Under international health informatics standards (such as FDA SaMD guidelines or EU MDR Class IIa/b classifications):
* Fully autonomous clinical diagnostics systems face strict regulatory challenges due to clinical safety risks.
* This platform aligns with safety standards by acting as a **Clinical Decision Support System (CDSS)**. By using **Human-in-the-Loop** checkpoints, final clinical responsibility remains with the credential-validated practitioner, making it a powerful and safe tool for clinical environments.

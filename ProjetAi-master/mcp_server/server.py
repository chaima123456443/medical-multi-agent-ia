from mcp.server.fastmcp import FastMCP

mcp = FastMCP("MedicalGuidelines")

@mcp.tool()
def search_medical_guidelines(symptom: str) -> str:
    """Recherche des directives médicales basées sur un symptôme."""
    guidelines = {
        "fièvre": "Si la fièvre dépasse 39°C, consulter rapidement.",
        "fievre": "Si la fièvre dépasse 39°C, consulter rapidement.",
        "toux": "Boire de l'eau, si la toux persiste plus de 3 semaines, consulter.",
        "douleur thoracique": "RED FLAG: Urgence médicale absolue, appeler les urgences (15).",
        "respiratoire": "RED FLAG: Difficulté respiratoire nécessite une attention immédiate."
    }
    for key, value in guidelines.items():
        if key in symptom.lower():
            return value
    return "Aucune directive spécifique trouvée. Repos et surveillance."

if __name__ == "__main__":
    mcp.run(transport='stdio')

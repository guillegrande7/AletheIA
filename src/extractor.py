import os
from typing import List
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama  # <--- Cambiado para que sea gratis
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv

# Cargamos las credenciales (aunque para Ollama no son obligatorias, mejor dejarlas)
load_dotenv()

# Definimos el esquema de salida EXACTAMENTE como lo tenías
class Claim(BaseModel):
    text: str = Field(description="La afirmación específica extraída del texto.")
    category: str = Field(description="Categoría (Salud, Economía, Política, etc.)")
    why_verifiable: str = Field(description="Breve razón de por qué esto se puede verificar con datos.")

class ClaimList(BaseModel):
    claims: List[Claim]

def extraer_afirmaciones(texto_input: str):
    # Cambiamos ChatOpenAI por ChatOllama manteniendo la lógica
    # El parámetro format="json" es CRUCIAL para que Ollama no falle con Pydantic
    llm = ChatOllama(model="llama3", temperature=0, format="json")
    
    # Configuramos el parser con tu esquema original
    parser = JsonOutputParser(pydantic_object=ClaimList)

    # Tu prompt original (que estaba muy bien definido)
    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "Eres un analista de datos y fact-checker profesional. "
            "Tu objetivo es identificar afirmaciones de HECHOS en un discurso. "
            "\nREGLAS:\n"
            "1. Ignora opiniones (ej: 'Me parece mal...').\n"
            "2. Ignora saludos y retórica.\n"
            "3. Extrae solo frases que contengan datos, cifras, comparaciones históricas o eventos específicos.\n"
            "{format_instructions}"
        )),
        ("user", "Analiza el siguiente discurso y extrae las afirmaciones verificables:\n{discurso}")
    ]).partial(format_instructions=parser.get_format_instructions())

    # Cadena de ejecución
    chain = prompt | llm | parser
    
    resultado = chain.invoke({"discurso": texto_input})
    # Ollama a veces devuelve el objeto directamente o dentro de una lista, 
    # nos aseguramos de devolver la lista de claims
    return resultado["claims"]

# --- Bloque de prueba (Tu test original) ---
if __name__ == "__main__":
    test_discurso = """
    Hola a todos. Es indignante cómo está el país. 
    Debéis saber que la tasa de criminalidad ha subido un 15% en el último trimestre. 
    Además, el gobierno ha gastado 300 millones en alfombras nuevas mientras el PIB caía.
    Yo creo que esto es una gestión nefasta y deberíamos protestar.
    """
    
    print("Extrayendo afirmaciones con Llama 3 (Local)...")
    lista_claims = extraer_afirmaciones(test_discurso)
    
    for i, c in enumerate(lista_claims, 1):
        print(f"\n{i}. [{c['category']}] Claim: {c['text']}")
        print(f"   Razón: {c['why_verifiable']}")
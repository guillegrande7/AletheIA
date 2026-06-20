import os
import json
from typing import List
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv

# Cargamos las credenciales
load_dotenv()

# Definimos el esquema de salida
class Claim(BaseModel):
    text: str = Field(description=(
        "Afirmación atómica, unívoca y AUTOCONTENIDA extraída del discurso. "
        "OBLIGATORIO: el texto debe incluir el sujeto completo (quién o qué hace la acción) aunque se repita respecto a otro claim. "
        "PROHIBIDO: fragmentos que dependan de otra frase para tener sentido, como 'Elimina la artrosis en 3 semanas' sin indicar qué la elimina. "
        "CORRECTO: 'El aceite de coco orgánico tomado en ayunas elimina la artrosis en 3 semanas'. "
        "Si el discurso contiene una afirmación compleja o compuesta, descompónla en micro-afirmaciones independientes que cada una sea comprensible por sí sola."
    ))
    category: str = Field(description="Categoría (Salud, Economía, Política, etc.)")
    why_verifiable: str = Field(description="Breve razón de por qué esta micro-afirmación se puede verificar con datos.")
    search_context: str = Field(
        default="",
        description=(
            "Anclas de búsqueda en texto libre (máximo 8 palabras): país o región, período temporal "
            "y magnitud numérica clave. Solo para afirmaciones con contexto espacio-temporal específico. "
            "Deja vacío si el hecho es un principio científico universal sin geografía ni tiempo concretos. "
            "Ejemplos: 'España 2026 criminalidad 15%', 'España PIB último trimestre 2026', ''."
        )
    )

class ClaimList(BaseModel):
    claims: List[Claim]

def extraer_afirmaciones(texto_input: str, connector = None):
    """
    Extrae afirmaciones verificables usando el conector LLM proporcionado y structured outputs,
    o cae de vuelta a ChatOllama local con JSON mode si no se suministra conector.
    """
    parser = JsonOutputParser(pydantic_object=ClaimList)
    format_instructions = parser.get_format_instructions()

    prompt_template = ChatPromptTemplate.from_messages([
        ("system", (
            "Eres un fact-checker profesional. Tu tarea es extraer HECHOS FALSIFICABLES de un discurso.\n\n"
            "UN HECHO VERIFICABLE cumple TODOS estos criterios:\n"
            "  - Es falsificable: puede ser CIERTO o FALSO mediante evidencia objetiva.\n"
            "  - Contiene al menos uno de: cifras concretas, mecanismos biologicos/quimicos, "
            "propiedades medibles, datos estadisticos, eventos historicos documentados.\n\n"
            "EXCLUYE SIEMPRE (aunque suenen a hecho):\n"
            "  - Consejos o instrucciones: 'debes', 'necesitas', 'tienes que', 'intenta', 'evita'.\n"
            "  - Atribuciones causales vagas: 'el problema es X', 'la causa es Y', 'la clave esta en Z'.\n"
            "  - Valoraciones sin medida: 'es mejor', 'es malo', 'es ideal', 'es importante'.\n"
            "  - Generalizaciones sin dato concreto: 'X ayuda', 'Y es bueno para', 'Z funciona'.\n\n"
            "CAMPO search_context — INSTRUCCIÓN DE ANCLAJE ENTORNO-GLOBAL:\n"
            "  Este campo NO debe evaluar la afirmación de forma aislada. Analiza el discurso completo"
            "  para rescatar el marco geográfico (país/región) y temporal (año/época) global en el que se enmarca el orador.\n"
            "  Rellena este campo en TODOS los claims extraídos con esas palabras clave de anclaje (máximo 8 palabras), "
            "  incluso si una frase individual no las repite de forma explícita.\n"
            "  - Si el orador dice al inicio 'aquí en México' o habla de 'la inflación de este mes' en un contexto actual (año 2026), "
            "    arrastra 'México 2026' al search_context de cada claim de ese texto.\n"
            "  - Deja completamente vacío ('') SI Y SOLO SI el discurso completo no aporta ninguna coordenada geográfica "
            "    ni temporal, o si el hecho es un principio científico universal y atemporal.\n\n"
            "Extrae un maximo de 5 claims. Prioriza los mas especificos con mayor sustento empirico posible.\n"
            "{format_instructions}"
        )),
        ("user", "Extrae los hechos verificables del siguiente discurso:\n{discurso}")
    ]).partial(format_instructions=format_instructions)

    try:
        if connector is not None:
            # Formateamos el prompt como string
            prompt_str = prompt_template.format(discurso=texto_input)
            
            print(f"🤖 Extrayendo afirmaciones usando conector estructurado (Instructor): {connector.model_name}")
            response_obj = connector.generate_structured(prompt_str, ClaimList)
            
            if hasattr(response_obj, "model_dump"):
                resultado = response_obj.model_dump()
            else:
                resultado = response_obj.dict()
        else:
            # Lógica anterior (fallback local)
            print("🤖 Extrayendo afirmaciones usando ChatOllama local (Llama3)")
            from langchain_ollama import ChatOllama
            llm = ChatOllama(model="llama3", temperature=0, format="json")
            chain = prompt_template | llm | parser
            resultado = chain.invoke({"discurso": texto_input})

        # Normalización y sanitización de claims extraídos
        claims_list = []
        if isinstance(resultado, list):
            if len(resultado) > 0 and isinstance(resultado[0], dict) and "claims" in resultado[0]:
                claims_list = resultado[0]["claims"]
            else:
                claims_list = resultado
        elif isinstance(resultado, dict):
            if "claims" in resultado:
                claims_list = resultado["claims"]
            else:
                for val in resultado.values():
                    if isinstance(val, list):
                        claims_list = val
                        break
                if not claims_list and "text" in resultado:
                    claims_list = [resultado]

        normalized_claims = []
        for c in claims_list:
            if isinstance(c, dict) and "text" in c:
                normalized_claims.append({
                    "text":           c.get("text", "").strip(),
                    "category":       c.get("category", "General").strip(),
                    "why_verifiable": c.get("why_verifiable", "").strip(),
                    "search_context": c.get("search_context", "").strip(),
                })
        return normalized_claims



    except Exception as e:
        print(f"❌ Error crítico en extraer_afirmaciones: {e}")
        return []


# --- Bloque de prueba (Test) ---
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
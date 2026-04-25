import requests
import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

class FactChecker:
    def __init__(self):
        self.api_key = os.getenv("GOOGLE_FACTCHECK_API_KEY")
        self.endpoint = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
        self.llm = ChatOllama(model="llama3", temperature=0)

    def generar_query_busqueda(self, claim_text):
        """Convierte una frase larga en palabras clave efectivas"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", """
Eres un experto en investigación periodística. 
Tu objetivo es crear una búsqueda en Google para verificar una afirmación.
Es CRÍTICO que incluyas el contexto (país, institución o persona) si aparece en el texto.
Ejemplo: 'Hemos encarcelado miles' en un video de El Salvador -> 'cifras encarcelados El Salvador Bukele'.
Responde solo con las palabras clave."""),
            ("user", f"Afirmación: {claim_text}")
        ])
        chain = prompt | self.llm
        # Llama 3 devolverá algo como: "inflación España 12%"
        return chain.invoke({}).content.strip()

    def buscar_en_google(self, claim_text):
        # PRIMERO: Optimizamos la frase para la API
        query_optimizada = self.generar_query_busqueda(claim_text)
        print(f"🔎 Buscando como: '{query_optimizada}'") # Para que veas qué hace

        params = {
            "query": query_optimizada, # Usamos la query limpia
            "key": self.api_key,
            "languageCode": "es"
        }
        
        response = requests.get(self.endpoint, params=params)
        if response.status_code == 200:
            return response.json().get("claims", [])
        return []

    def contrastar_veredicto(self, claim_original, evidencia_api):
        if not evidencia_api:
            # Aquí está el truco: si Google no sabe, le preguntamos a Llama 3
            prompt_fallback = ChatPromptTemplate.from_messages([
                ("system", "Eres un analista experto. No hay fact-checks oficiales para esta frase. Usa tu conocimiento interno para decir si es verdadera o falsa."),
                ("user", f"Afirmación: {claim_original}\n\nAnaliza esta frase científicamente o lógicamente.")
            ])
            analisis_ia = (prompt_fallback | self.llm).invoke({}).content
            return {
                "analisis": f"⚠️ SIN VERIFICACIÓN OFICIAL (Análisis IA): {analisis_ia}",
                "urls": []
            }

        print(f"\n--- 📚 EVIDENCIAS ENCONTRADAS POR GOOGLE ({len(evidencia_api)}) ---")
        
        contexto_para_llm = ""
        lista_urls = []
        
        for i, item in enumerate(evidencia_api[:3], 1):
            review = item["claimReview"][0]
            fuente = review["publisher"]["name"]
            rating = review["textualRating"]
            titulo = item.get("text", "Sin título")
            url = review.get("url", "Sin URL")
            
            print(f"[{i}] FUENTE: {fuente} | RATIO: {rating}")
            
            # Guardamos la URL para el informe
            lista_urls.append({"fuente": fuente, "url": url})
            
            # Preparamos el contexto para que el LLM razone
            contexto_para_llm += f"- Fuente: {fuente}. Veredicto: {rating}. Resumen: {titulo}.\n"

        prompt = ChatPromptTemplate.from_messages([
            ("system", "Eres un juez de veracidad. Tu tarea es comparar la frase del influencer con las evidencias de fact-checkers."),
            ("user", f"""
            FRASE DEL INFLUENCER: "{claim_original}"
            EVIDENCIAS ENCONTRADAS:
            {contexto_para_llm}
            
            Responde brevemente:
            1. Veredicto final (Cierto, Falso o Engañoso).
            2. Justificación técnica en una frase.
            """)
        ])

        respuesta = (prompt | self.llm).invoke({})
        
        # Devolvemos AMBAS cosas por separado
        return {
            "analisis": respuesta.content,
            "urls": lista_urls
        }
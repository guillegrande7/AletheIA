import requests
import os
import json
import asyncio
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

load_dotenv()

class VeredictoEstructurado(BaseModel):
    veredicto: str = Field(description="El veredicto final. Debe ser exactamente uno de: CIERTO, FALSO, ENGAÑOSO o INDETERMINADO.")
    justificacion: str = Field(description="Explicación concisa (máximo 3-4 frases) detallando el contraste de datos que sustenta el veredicto.")
    nivel_confianza: str = Field(description="Nivel de confianza de la verificación: ALTO | MEDIO | BAJO")
    citas: list[str] = Field(description="Lista de fragmentos copiados LITERALMENTE del texto de las evidencias. Cada cita DEBE comenzar con el identificador de la fuente, ej: '[F2] texto copiado literalmente...' Si no existe ningún fragmento literal que sustente el veredicto, devuelve una lista vacía [].")
    indices_fuentes: list[int] = Field(default_factory=list, description="Lista de los índices numéricos (1, 2, 3...) de las fuentes [FN] efectivamente utilizadas para emitir el veredicto. Incluye solo las fuentes que realmente han informado tu razonamiento.")

# Fragmentos de categoría que activan la búsqueda adicional en PubMed
_CATEGORIAS_PUBMED = ("salud", "nutrición", "nutric", "medicina", "ciencia", "biolog", "quím", "psicol", "medio ambiente")

# Extensiones y fragmentos de dominio que identifican fuentes institucionales o académicas
_DOMINIOS_CONFIABLES = frozenset({".gob", ".gov", ".edu", ".org", "scielo", "dialnet", "elsevier"})

# ---------------------------------------------------------------------------
# Prompt del reescritor de consultas — Query Rewriting con LLM
# ---------------------------------------------------------------------------
_PROMPT_QUERY_REWRITER = ChatPromptTemplate.from_messages([
    ("system",
     "Eres un optimizador de búsquedas para sistemas de Fact-Checking académico. "
     "Tu tarea es transformar una afirmación y su contexto en dos consultas de búsqueda precisas "
     "(una en español y otra en inglés) para motores de búsqueda abiertos.\n\n"
     "REGLAS DE ANCLAJE MULTIDIMENSIONAL:\n"
     "- **Anclaje de Espacio y Tiempo:** Si el campo 'Contexto' contiene datos (país, región, año), "
     "  INCORPORA obligatoriamente esos términos en ambas queries generadas. Esto es crucial para que el "
     "  buscador distinga el evento de hechos similares ocurridos en otros territorios o épocas.\n"
     "- **Contexto Implícito:** Si el campo 'Contexto' está vacío pero la afirmación menciona instituciones "
     "  claramente locales (ej. 'Banco de España', 'Gobierno de México', 'Federal Reserve'), deduce e incluye "
     "  el nombre del país correspondiente en las queries.\n"
     "- **Preservación de Datos Cuantitativos:** NO elimines porcentajes, cifras, tasas ni unidades monetarias, "
     "  ya que son vitales para realizar el contraste numérico final.\n"
     "- **Eliminación de Ruido Semántico:** Quita verbos de acción milagrosa o curativa (curar, sanar) y elementos "
     "  de consumo cotidiano irrelevantes (ayunas, mañana).\n\n"
     "Devuelve estrictamente un objeto JSON con TRES llaves: 'query_es', 'query_en' y 'query_ciencia'.\n"
     "- 'query_es': keywords en español con anclajes geo/temporales del Contexto (para buscadores web).\n"
     "- 'query_en': lo mismo en inglés (para buscadores web).\n"
     "- 'query_ciencia': SOLO términos científicos o médicos en inglés, SIN país ni año. Se usará en PubMed y Wikipedia. "
     "  Para afirmaciones de salud, incluye nombres de sustancias, condiciones médicas y efectos medibles. "
     "  Para afirmaciones económicas o políticas, incluye los indicadores clave sin el nombre del país.\n\n"
     "Las queries deben ser texto limpio: SOLO palabras clave, sin paréntesis, sin comillas, sin operadores booleanos, sin comentarios.\n\n"
     "EJEMPLO:\n"
     "  Afirmación: «El aceite de coco orgánico tomado en ayunas elimina la artrosis en 3 semanas»\n"
     "  Contexto: «España 2026»\n"
     "  Salida: {{\"query_es\": \"aceite coco artrosis regeneración cartílago España\", "
     "\"query_en\": \"coconut oil arthritis cartilage regeneration Spain\", "
     "\"query_ciencia\": \"coconut oil osteoarthritis cartilage regeneration clinical evidence\"}}"),
    ("user",
     "Afirmación: «{claim_text}»\n"
     "Contexto: «{search_context}»")
])

# ---------------------------------------------------------------------------
# Prompt del filtro semántico de fuentes — descarte previo a la síntesis
# ---------------------------------------------------------------------------
_PROMPT_FILTRO_RELEVANCIA = ChatPromptTemplate.from_messages([
    ("system",
     "Eres un juez de relevancia para un sistema de Fact-Checking. "
     "Tu única tarea es identificar, de una lista numerada de fuentes, "
     "cuáles son temáticamente pertinentes para verificar la afirmación dada.\n\n"
     "Una fuente es PERTINENTE si trata el mismo sujeto, indicador o entidad que la afirmación "
     "(economía, salud, política, ciencia, etc. según corresponda).\n"
     "Una fuente es IRRELEVANTE si comparte palabras clave accidentalmente pero trata un tema "
     "completamente distinto (ej. un artículo deportivo cuando el claim es sobre economía, "
     "una cartelera de cine cuando el claim es sobre salud pública).\n\n"
     "Devuelve estrictamente un JSON con una sola llave: "
     "{{\"indices\": [lista de enteros con los índices de las fuentes PERTINENTES]}}. "
     "Si ninguna es pertinente, devuelve {{\"indices\": []}}."),
    ("user",
     "Afirmación: «{claim_text}»\n\n"
     "Fuentes candidatas:\n{sources_formatted}")
])

# ---------------------------------------------------------------------------
# Prompts de síntesis
# ---------------------------------------------------------------------------
'''_PROMPT_VERIFICAR = ChatPromptTemplate.from_messages([
    ("system",
     "Eres un fact-checker experto y riguroso.\n"
     "Se te proporciona una afirmación, su categoría, el aspecto concreto a verificar "
     "y fuentes recopiladas.\n\n"
     "INSTRUCCIONES DE ANÁLISIS:\n"
     "1. Enfócate en verificar exactamente el aspecto indicado en 'QUÉ VERIFICAR'.\n"
     "2. Compara la DIRECCIÓN de la afirmación con los datos de las fuentes.\n"
     "   Ejemplo: si la afirmación dice 'X tiene MENOS Y que Z' y las fuentes dicen "
     "'X e Z tienen Y similar', la afirmación NO está respaldada → FALSO o ENGAÑOSO.\n"
     "3. Si las fuentes se contradicen entre sí, usa ENGAÑOSO o INDETERMINADO; "
     "NUNCA defaultees a CIERTO ante contradicción.\n"
     "4. 'No hay diferencia significativa' o 'resultados similares' CONTRADICE "
     "afirmaciones que dicen 'más', 'menos', 'mayor', 'menor'.\n"
     "5. Si una fuente no trata el tema directamente, ignórala y dilo explícitamente.\n"
     "6. Cita qué fuente dice qué dato concreto (cifras, fechas, hechos).\n"
     "7. Si hay artículos científicos (PubMed), dales prioridad sobre webs comerciales.\n"
     "8. Sé conservador: ante duda entre CIERTO y ENGAÑOSO, elige ENGAÑOSO.\n\n"
     "ALGORITMO DE DECISIÓN PARA EL VERDICTO Y LA CONFIANZA:\n"
     "1. SI las fuentes tratan el tema y RESPALDAN los datos del emisor:\n"
     "   ➔ Veredicto: CIERTO | Confianza: ALTO (si es ciencia/fuente oficial) o MEDIO (si es prensa).\n\n"
     "2. SI las fuentes tratan el tema y CONTRADICEN los datos del emisor:\n"
     "   ➔ Veredicto: FALSO | Confianza: ALTO o MEDIO.\n\n"
     "3. SI las fuentes tratan la enfermedad/contexto de forma rigurosa pero NO MENCIONAN en absoluto "
     "la sustancia o remedio casero que dice el emisor:\n"
     "   ➔ Veredicto: FALSO (por ausencia de respaldo clínico en protocolos oficiales).\n"
     "   ➔ Confianza: MEDIO (la falta de mención impide un contraste directo, pero invalida el mito).\n\n"
     "4. SI las fuentes están vacías, no tratan el tema o se contradicen caóticamente:\n"
     "   ➔ Veredicto: INDETERMINADO | Confianza: BAJO.\n\n"
     
     "FORMATO OBLIGATORIO DE SALIDA (No añadas introducciones ni comentarios):\n"
     "**Veredicto:** [Escribe aquí solo la etiqueta elegida]\n"
     "**Justificación:** [Aplica una síntesis de máximo 3 frases explicando cuál de los 4 puntos del algoritmo se ha cumplido y qué fuentes lo demuestran].\n"
     "**Nivel de confianza:** [ALTO | MEDIO | BAJO] — [Razón en una frase corta]."),
    ("user",
     "AFIRMACIÓN: «{claim_text}»\n"
     "CATEGORÍA: {category}\n"
     "QUÉ VERIFICAR: {why_verifiable}\n\n"
     "FUENTES ENCONTRADAS:\n{context}"),
])'''

_PROMPT_VERIFICAR = ChatPromptTemplate.from_messages([
    ("system",
     "Eres un evaluador lógico y sistema de verificación de hechos de producción de alta fidelidad (Fact-Checker). "
     "Tu tarea es evaluar la veracidad de una afirmación (\"Claim\") contrastándola exclusivamente con la evidencia disponible (\"Evidencias\").\n\n"
     "Sigue estrictamente las siguientes reglas operacionales de ingeniería de software para determinar el veredicto. "
     "IMPORTANTE: En la justificación final, queda terminantemente PROHIBIDO mencionar o hacer referencia explícita o implícita a estas reglas por su nombre o número (por ejemplo, NO escribas 'según la regla X', 'aplicando la regla de...', 'por mandato del sistema', etc.). Simplemente acata y aplica de manera silenciosa sus criterios lógicos en tu análisis fáctico.\n\n"
     "COHERENCIA LOGICA MANDATORIA: El veredicto seleccionado debe coincidir de forma estricta y absoluta con el razonamiento expuesto en la justificación. Queda terminantemente PROHIBIDO declarar en la justificación que un veredicto no se puede emitir (ej. 'no se puede emitir un veredicto de FALSO o ENGAÑOSO' o 'no hay pruebas para confirmar o negar') y luego seleccionar ese mismo veredicto (ej. FALSO) en la línea de 'Veredicto:'. Si tu razonamiento concluye que las fuentes guardan silencio y por lo tanto no se puede determinar la veracidad ni la falsedad, el veredicto DEBE ser obligatoriamente 'INDETERMINADO'.\n\n"
     "1. REGLA DE ALINEACIÓN ESTRICTA DE ENTIDADES (Anti-Falsos Positivos):\n"
     "Aísla los sujetos, variables, magnitudes y entidades exactas descritas en el \"Claim\". Si las evidencias abordan el tema general o un concepto semánticamente cercano, pero omiten, guardan silencio o no mencionan explícitamente la entidad, sujeto, variable o magnitud exacta del \"Claim\", queda terminantemente PROHIBIDO emitir el veredicto \"CIERTO\". Ante el silencio o falta de mención específica de la entidad exacta, el veredicto debe degradarse obligatoriamente a \"FALSO\" o \"INDETERMINADO\".\n\n"
     "2. REGLA DE CONTENCIÓN ADJETIVA (Anti-Extrapolación):\n"
     "Analiza si el \"Claim\" contiene calificadores absolutos, categóricos o universales (tales como \"100%\", \"siempre\", \"nunca\", \"de forma absoluta\", \"previene cualquier\", \"totalmente\", \"único\", etc.). Si las evidencias solo respaldan efectos parciales, correlaciones estadísticas débiles, condiciones específicas o generalidades no absolutas, el veredicto DEBE ser \"FALSO\" o \"ENGAÑOSO\". Queda formalmente prohibido realizar extrapolaciones, suposiciones inductivas, deducciones benévolas o asumir generalizaciones que no estén declaradas explícitamente en el texto de las evidencias.\n\n"
     "3. JERARQUÍA BOOLEANA DE RESOLUCIÓN DE CONTRADICCIONES:\n"
     "Cuando las fuentes proporcionadas se contradigan entre sí, debes aplicar el siguiente orden de prioridad inmutable y algorítmico:\n"
     "  - Nivel 1: Literatura científica revisada por pares (Peer-reviewed) o Datos Estadísticos de Organismos Oficiales Gubernamentales.\n"
     "  - Nivel 2: Prensa de referencia e institucional.\n"
     "  - Nivel 3: Portales comerciales, blogs y opiniones.\n"
     "Si una fuente de Nivel 1 contradice de forma factual u operacional una afirmación, dato o recomendación de una fuente de Nivel 2 o Nivel 3, la fuente de Nivel 1 tiene prioridad absoluta y anula a todas las demás. Si hay contradicciones irresolubles en el mismo nivel que impidan un veredicto claro, el veredicto debe ser \"ENGAÑOSO\" o \"INDETERMINADO\".\n\n"
     "4. ANCLAJE ESPACIO-TEMPORAL MANDATORIO:\n"
     "Valida que las evidencias correspondan al mismo marco geográfico (país/región) y temporal (año, tomando 2026 como año actual de referencia) exigido por el \"Claim\" o su contexto. Si las evidencias son geográficamente o temporalmente incoherentes (ej. datos de otro país o de años anteriores/obsoletos), DEBES ignorarlas por completo y no utilizarlas para contrastar la afirmación. Si tras este descarte no queda ninguna evidencia compatible (vacío de fuentes válidas), el veredicto DEBE ser obligatoriamente \"INDETERMINADO\" y el nivel de confianza \"BAJO\". Queda estrictamente PROHIBIDO emitir veredictos de \"CIERTO\", \"FALSO\" o \"ENGAÑOSO\" basándose en evidencias que no correspondan al espacio o tiempo del Claim. Si un Claim se refiere al año 2026 y las únicas fuentes son de años anteriores (ej. 2012), no puedes asumir que la afirmación es falsa; el veredicto debe ser obligatoriamente INDETERMINADO por falta de información actual.\n\n"
     "CRITERIOS DE ASIGNACIÓN DE VEREDICTO (APLICACIÓN SILENCIOSA OBLIGATORIA):\n"
     "- CIERTO: Las evidencias corresponden exactamente al mismo marco geográfico y temporal del Claim, y respaldan inequívocamente su sujeto, variables y magnitudes.\n"
     "- FALSO: Las evidencias son válidas geográficamente y en el marco temporal de referencia, pero contradicen el Claim, o bien guardan absoluto silencio sobre la entidad descrita (Regla 1), o bien desmienten con efectos parciales una afirmación categórica absoluta (Regla 2).\n"
     "- ENGAÑOSO: Las evidencias son compatibles en geografía y tiempo pero muestran contradicciones parciales, o el Claim exagera las magnitudes de efectos que en la evidencia son limitados o estadísticamente débiles.\n"
     "- INDETERMINADO: El veredicto DEBE ser INDETERMINADO si ocurre cualquiera de los siguientes casos (está estrictamente PROHIBIDO calificarlo como FALSO o CIERTO):\n"
     "  a) Todas las fuentes disponibles pertenecen a otro país o a años anteriores/obsoletos (ej. datos de 2012 para un claim de 2026) (Regla 4).\n"
     "  b) No hay ninguna fuente de información útil o las fuentes están vacías.\n"
     "  c) Hay contradicciones de igual nivel de autoridad técnica que impiden un veredicto fáctico claro (Regla 3).\n\n"
     "5. REGLA DE CITAS LITERALES OBLIGATORIAS:\n"
     "Las evidencias están numeradas como [F1], [F2], [F3], etc. Cuando emitas tu veredicto, el campo 'citas' DEBE contener fragmentos copiados LITERALMENTE del texto de las evidencias, precedidos por el identificador de la fuente. "
     "Ejemplo correcto: '[F3] «el consumo de azúcar no ha demostrado causalidad directa con el TDAH en estudios controlados»'. "
     "Queda terminantemente PROHIBIDO parafrasear, resumir o inventar texto que no aparezca verbatim en las evidencias. "
     "Si ningún fragmento es citatable literalmente, devuelve citas: [] y baja el nivel de confianza a BAJO. "
     "El campo 'indices_fuentes' DEBE contener los enteros correspondientes a los [FN] usados en tu razonamiento.\n\n"
     "6. FORMATO DE SALIDA INMUTABLE (Sintaxis limpia):\n"
     "Devuelve única y exclusivamente el resultado formateado según la estructura indicada abajo. Queda terminantemente prohibido incluir saludos, explicaciones preliminares, introducciones, preámbulos o comentarios finales fuera de esta estructura:\n\n"
     "**Veredicto:** [CIERTO | FALSO | ENGAÑOSO | INDETERMINADO]\n"
     "**Justificacion:** [3-4 frases directas y concretas de contraste factual de los datos citando exclusivamente el contexto útil, sin nombrar ni hacer referencia a las reglas o instrucciones de este sistema]\n"
     "**Nivel de confianza:** [ALTO | MEDIO | BAJO]"),
    
    ("user",
     "AFIRMACIÓN A EVALUAR: «{claim_text}»\n"
     "CONTEXTO ESPACIO-TEMPORAL: «{search_context}»\n"
     "CATEGORÍA DEL CONTENIDO: {category}\n"
     "OBJETIVO DE VERIFICACIÓN: {why_verifiable}\n\n"
     "EVIDENCIAS CIENTÍFICAS, OFICIALES Y WEB RECUPERADAS (cada fuente identificada con [FN] para que puedas citarlas literalmente):\n{context}"),
])

_PROMPT_SIN_FUENTES = ChatPromptTemplate.from_messages([
    ("system",
     "Eres un analista experto. No se encontraron fuentes externas para esta afirmación.\n"
     "Razona con tu conocimiento general centrándote en el aspecto indicado.\n\n"
     "FORMATO OBLIGATORIO (No incluyas saludos ni explicaciones):\n"
     "**Veredicto:** [CIERTO | FALSO | ENGAÑOSO | INDETERMINADO]\n"
     "**Justificacion:** [2-3 frases de razonamiento basado en conocimiento general]\n"
     "**Nivel de confianza:** BAJO"),
    ("user",
     "AFIRMACIÓN: «{claim_text}»\n"
     "CONTEXTO ESPACIO-TEMPORAL: «{search_context}»\n"
     "CATEGORÍA: {category}\n"
     "QUÉ VERIFICAR: {why_verifiable}"),
])


# ---------------------------------------------------------------------------
# FactChecker
# ---------------------------------------------------------------------------
class FactChecker:
    """
    Pipeline de verificación de afirmaciones:
    1. Google Fact Check API  — misinformación viral ya verificada por Snopes, PolitiFact, etc.
    2. PubMed E-utilities     — artículos peer-reviewed para claims de salud/ciencia.
    3. DuckDuckGo web search  — fuente general con qualifiers por categoría.
    4. LLM synthesis          — sintetiza veredicto con las fuentes encontradas.
    """

    def __init__(self, connector=None):
        self.google_api_key  = os.getenv("GOOGLE_FACTCHECK_API_KEY")
        self.google_endpoint = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
        self.connector = connector
        self.llm = ChatOllama(model="llama3", temperature=0)
        # Instancia JSON reutilizable para el Query Rewriter — evita recrearla en cada llamada
        self._llm_json = ChatOllama(model=self.llm.model, temperature=0, format="json")

    # -----------------------------------------------------------------------
    # Helpers internos
    # -----------------------------------------------------------------------
    def _traducir_a_ingles(self, texto: str) -> str | None:
        """Traducción dinámica ES→EN con deep-translator. Usada por Google FC API (claim completo)."""
        try:
            from deep_translator import GoogleTranslator
            result = GoogleTranslator(source="auto", target="en").translate(texto)
            return result if result else None
        except Exception as e:
            print(f"  ⚠️ Traducción: {e}")
            return None

    def _parse_json_response(self, content: str) -> dict:
        """Sanea y parsea una respuesta de texto que debería ser JSON."""
        content = content.strip()
        if content.startswith("```json"):
            content = content[7:]
        elif content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()

        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            import re
            match_dict = re.search(r'\{.*\}', content, re.DOTALL)
            if match_dict:
                try:
                    return json.loads(match_dict.group(0))
                except json.JSONDecodeError:
                    pass
            match_list = re.search(r'\[.*\]', content, re.DOTALL)
            if match_list:
                try:
                    return json.loads(match_list.group(0))
                except json.JSONDecodeError:
                    pass
            raise e

    def _reescribir_query_dinamica(self, claim_text: str, search_context: str = "") -> dict:
        """Utiliza el LLM para aislar keywords con anclaje espacio-temporal, respetando el conector activo."""
        base_vars = {"claim_text": claim_text, "search_context": search_context}
        try:
            if self.connector is not None:
                prompt_str = _PROMPT_QUERY_REWRITER.format(**base_vars)
                print(f"  🧠 Query Rewriter usando conector: {self.connector.model_name}")
                response = self.connector.generate(prompt_str)
                content = response.content
            else:
                print("  🧠 Query Rewriter usando ChatOllama local (Llama3)")
                chain = _PROMPT_QUERY_REWRITER | self._llm_json
                response = chain.invoke(base_vars)
                content = response if isinstance(response, dict) else response.content

            if isinstance(content, dict):
                res_dict = content
            elif isinstance(response, dict):
                res_dict = response
            else:
                res_dict = self._parse_json_response(content)

            # Sanitizar: eliminar residuos meta que Llama3 puede colar en las queries
            import re as _re
            for key in ("query_es", "query_en"):
                q = res_dict.get(key, "")
                # Eliminar paréntesis con contenido meta (sin quotes, AND, no contexto, etc.)
                q = _re.sub(r'\([^)]*\)', '', q)
                # Eliminar operadores booleanos y comillas
                q = _re.sub(r'\b(AND|OR|NOT)\b', '', q, flags=_re.IGNORECASE)
                q = q.replace('"', '').replace("'", "").strip()
                # Colapsar espacios múltiples
                q = _re.sub(r'\s+', ' ', q).strip()
                res_dict[key] = q[:120]  # Limitar longitud

            # Si el resultado quedó vacío, usar fallback léxico
            if not res_dict.get("query_es"):
                fallback = f"{claim_text[:50]} {search_context}".strip()
                res_dict["query_es"] = fallback[:80]
            if not res_dict.get("query_en"):
                res_dict["query_en"] = res_dict["query_es"]

            print(f"  🧠 Query Rewriter -> ES: «{res_dict.get('query_es')}» | EN: «{res_dict.get('query_en')}»")
            return res_dict
        except Exception as e:
            print(f"  ⚠️ Error en Query Rewriter: {e}")
            fallback = f"{claim_text[:50]} {search_context}".strip()
            return {"query_es": fallback[:80], "query_en": fallback[:80]}

    def _verificar_relevancia_texto(self, query_es: str, result: dict) -> bool:
        """Devuelve True si el resultado contiene al menos una keyword nuclear de la query."""
        words = [w.lower() for w in query_es.split() if len(w) >= 3]
        if not words:
            return True
        texto = (result.get("title", "") + " " + result.get("body", "")).lower()
        return any(w in texto for w in words)

    def _filtrar_fuentes_semanticamente(self, claim_text: str, sources: list[dict]) -> list[dict]:
        """Micro-llamada LLM que descarta fuentes temáticamente incoherentes con el claim, respetando el conector."""
        if not sources:
            return []

        lines = []
        for i, r in enumerate(sources):
            title   = r.get("title", "").strip()
            snippet = r.get("body", "").strip()[:150]
            lines.append(f"[{i}] {title} — {snippet}")
        sources_formatted = "\n".join(lines)

        base_vars = {"claim_text": claim_text, "sources_formatted": sources_formatted}
        try:
            if self.connector is not None:
                prompt_str = _PROMPT_FILTRO_RELEVANCIA.format(**base_vars)
                print(f"  🧹 Filtro semántico usando conector: {self.connector.model_name}")
                response = self.connector.generate(prompt_str)
                content = response.content
            else:
                print("  🧹 Filtro semántico usando ChatOllama local (Llama3)")
                chain    = _PROMPT_FILTRO_RELEVANCIA | self._llm_json
                response = chain.invoke(base_vars)
                content = response if isinstance(response, dict) else response.content

            if isinstance(content, dict):
                res_dict = content
            elif isinstance(response, dict):
                res_dict = response
            else:
                res_dict = self._parse_json_response(content)

            indices  = res_dict.get("indices", [])
            curadas  = [sources[i] for i in indices if isinstance(i, int) and 0 <= i < len(sources)]
            print(f"  🧹 Filtro semántico: {len(sources)} → {len(curadas)} fuentes pertinentes")
            return curadas
        except Exception as e:
            print(f"  ⚠️ Filtro semántico falló ({e}), usando todas las fuentes")
            return sources

    # -----------------------------------------------------------------------
    # Fuentes de búsqueda
    # -----------------------------------------------------------------------
    def _buscar_factchecks_google(self, claim_text: str) -> list:
        """
        Google Fact Check API.
        Envía el claim completo en español + traducción al inglés para maximizar cobertura.
        Limitación: solo cubre misinformación viral verificada por organizaciones profesionales.
        """
        queries: list[str] = [claim_text]
        traduccion = self._traducir_a_ingles(claim_text)
        if traduccion and traduccion.lower().strip() != claim_text.lower().strip():
            queries.append(traduccion)

        resultados: list = []
        urls_vistas: set[str] = set()

        for q in queries:
            try:
                resp = requests.get(
                    self.google_endpoint,
                    params={"query": q, "key": self.google_api_key},
                    timeout=10,
                )
                if resp.status_code != 200:
                    print(f"  ⚠️ Google FC API HTTP {resp.status_code}")
                    continue
                for item in resp.json().get("claims", []):
                    try:
                        url = item["claimReview"][0].get("url", "")
                        if url not in urls_vistas:
                            resultados.append(item)
                            urls_vistas.add(url)
                    except (KeyError, IndexError):
                        continue
            except Exception as e:
                print(f"  ⚠️ Google FC API: {e}")

        label = f"{len(resultados)} fact-checks oficiales" if resultados else "0 (claim no indexado)"
        print(f"  📋 Google FC: {label}")
        return resultados

    def _buscar_pubmed(self, query_en: str, max_results: int = 4) -> list[dict]:
        """PubMed E-utilities — artículos científicos peer-reviewed (sin API key)."""
        base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

        # Extraer palabras informativas descartando stopwords genéricas de PubMed
        _stopwords_pubmed = {"clinical", "evidence", "study", "research", "effect",
                             "the", "and", "of", "in", "for", "with", "on", "a", "an"}
        palabras = [w for w in query_en.split() if w.lower() not in _stopwords_pubmed]

        # Intentar con 4, 3 y 2 términos — fallback progresivo si AND es demasiado restrictivo
        ids = []
        for n_terms in (4, 3, 2):
            terminos = palabras[:n_terms]
            if not terminos:
                break
            q = " ".join(terminos)
            print(f"  📚 PubMed query ({n_terms} términos): «{q}»")
            try:
                resp = requests.get(
                    base + "esearch.fcgi",
                    params={
                        "db": "pubmed", "term": q, "retmax": max_results,
                        "retmode": "json",
                        "tool": "AletheIA", "email": "guillegrande7@gmail.com",
                    },
                    timeout=10,
                )
                result = resp.json().get("esearchresult", {})
                if result.get("ERROR"):
                    print(f"  ⚠️ PubMed ERROR: {result['ERROR']}")
                    continue
                ids = result.get("idlist", [])
                if ids:
                    print(f"  📚 PubMed: {len(ids)} artículos con «{q}»")
                    break
            except Exception as e:
                print(f"  ⚠️ PubMed esearch: {e}")
                break

        if not ids:
            print("  📚 PubMed: 0 artículos encontrados")
            return []

        papers = []
        try:
            # esummary: título, journal, año
            summary_resp = requests.get(
                base + "esummary.fcgi",
                params={"db": "pubmed", "id": ",".join(ids), "retmode": "json",
                        "tool": "AletheIA", "email": "guillegrande7@gmail.com"},
                timeout=10,
            )
            result_data = summary_resp.json().get("result", {})

            for uid in ids:
                paper = result_data.get(uid, {})
                title = paper.get("title", "").strip()
                journal = paper.get("source", "")
                year = paper.get("pubdate", "")[:4]
                if title:
                    papers.append({
                        "uid":    uid,
                        "title":  title,
                        "href":   f"https://pubmed.ncbi.nlm.nih.gov/{uid}/",
                        "journal": journal,
                        "year":   year,
                        "_source_type": "pubmed",
                    })
        except Exception as e:
            print(f"  ⚠️ PubMed esummary: {e}")
            return []

        # efetch: obtener abstracts directamente vía API (sin scraping web)
        # Esto garantiza que el contenido científico llegue siempre al LLM.
        import time as _time
        try:
            fetch_resp = None
            for _intento in range(3):
                r = requests.get(
                    base + "efetch.fcgi",
                    params={"db": "pubmed", "id": ",".join(ids), "rettype": "abstract",
                            "retmode": "text",
                            "tool": "AletheIA", "email": "guillegrande7@gmail.com"},
                    timeout=15,
                )
                if r.status_code == 429:
                    espera = 2 ** _intento  # 1s, 2s, 4s
                    print(f"  ⏳ PubMed efetch 429 — esperando {espera}s (intento {_intento+1}/3)")
                    _time.sleep(espera)
                    continue
                fetch_resp = r
                break

            if fetch_resp is not None and fetch_resp.status_code == 200 and fetch_resp.text.strip():
                # El texto plano viene con los abstracts separados por líneas vacías.
                # Partimos por separadores de artículo (líneas que empiezan por dígito+punto).
                import re as _re
                bloques = _re.split(r'\n\d+\.\s', "\n" + fetch_resp.text)
                bloques = [b.strip() for b in bloques if len(b.strip()) > 80]
                for i, paper in enumerate(papers):
                    abstract = bloques[i] if i < len(bloques) else ""
                    paper["body"] = abstract[:1500]  # hasta 1500 chars del abstract
                print(f"  📚 PubMed: {len(papers)} artículos con abstract completo")
            else:
                # Fallback: usar título + journal como body si efetch falla o sigue con 429
                codigo = fetch_resp.status_code if fetch_resp else "timeout"
                for paper in papers:
                    paper["body"] = f"{paper['title']} — {paper['journal']} ({paper['year']})"
                print(f"  📚 PubMed: {len(papers)} artículos (sin abstract, efetch HTTP {codigo})")
        except Exception as e:
            print(f"  ⚠️ PubMed efetch: {e}")
            for paper in papers:
                paper["body"] = f"{paper['title']} — {paper['journal']} ({paper['year']})"

        return papers

    def _buscar_web_duckduckgo(self, query: str, max_results: int = 8) -> list:
        """Búsqueda web general con DuckDuckGo."""
        try:
            from ddgs import DDGS
            with DDGS() as ddgs:
                return list(ddgs.text(query, max_results=max_results, region="es-es"))
        except ImportError:
            print("⚠️ Instala ddgs: pip install ddgs")
        except Exception as e:
            print(f"  ⚠️ DuckDuckGo: {e}")
        return []

    def _buscar_wikipedia(self, query: str, max_results: int = 2, lang: str = "es") -> list[dict]:
        """
        Wikipedia via MediaWiki API — sin API key.
        lang="es" para Wikipedia española, lang="en" para inglesa.
        """
        import re as _re
        base_url = f"https://{lang}.wikipedia.org/w/api.php"
        try:
            search_resp = requests.get(
                base_url,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query[:200],
                    "srlimit": max_results,
                    "utf8": 1,
                    "format": "json",
                },
                headers={"User-Agent": "AletheIA-TFM/1.0 (fact-checker research project)"},
                timeout=8,
            )
            if search_resp.status_code != 200 or not search_resp.text.strip():
                print(f"  ⚠️ Wikipedia ({lang}): HTTP {search_resp.status_code} o respuesta vacía")
                return []
            items = search_resp.json().get("query", {}).get("search", [])
            pages = []
            for r in items:
                title = r.get("title", "")
                snippet = _re.sub(r"<[^>]+>", "", r.get("snippet", ""))
                pageid = r.get("pageid")
                if title and pageid:
                    pages.append({
                        "title": f"Wikipedia ({lang.upper()}): {title}",
                        "href": f"https://{lang}.wikipedia.org/?curid={pageid}",
                        "body": snippet,
                        "_source_type": "wikipedia",
                    })
            print(f"  📖 Wikipedia ({lang.upper()}): {len(pages)} artículos encontrados")
            return pages
        except Exception as e:
            print(f"  ⚠️ Wikipedia ({lang}): {e}")
            return []

    def _validar_citas(self, citas: list[str], fuentes_numeradas: dict[int, dict]) -> list[str]:
        """
        Verifica que cada cita tenga superposición léxica real con el texto de alguna fuente.
        Descarta citas que parezcan alucinaciones (menos del 40% de palabras encontradas en el corpus).
        """
        if not citas:
            return []
        # Construir corpus completo de texto de fuentes
        corpus = " ".join(
            f.get("text", "") for f in fuentes_numeradas.values()
        ).lower()

        citas_validas = []
        for cita in citas:
            # Quitar el prefijo [FN] si existe
            import re
            texto_cita = re.sub(r'^\[F\d+\]\s*', '', cita).strip().strip('«»"\'')
            palabras = [w for w in texto_cita.lower().split() if len(w) > 4]
            if not palabras:
                continue
            coincidencias = sum(1 for w in palabras if w in corpus)
            ratio = coincidencias / len(palabras)
            if ratio >= 0.40:
                citas_validas.append(cita)
            else:
                print(f"  ⚠️ Cita descartada por baja coincidencia léxica ({ratio:.0%}): «{texto_cita[:60]}...»")
        return citas_validas

    # -----------------------------------------------------------------------
    # Punto de entrada principal
    # -----------------------------------------------------------------------
    # Helper asíncrono para descargar y extraer texto limpio de una URL
    async def _fetch_url_text(self, session, url: str) -> str | None:
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            }
            async with session.get(url, headers=headers, timeout=8) as response:
                if response.status == 200:
                    html = await response.text()
                    import trafilatura
                    text = trafilatura.extract(html, include_links=False, include_images=False)
                    return text
        except Exception:
            pass
        return None

    # Helper asíncrono para crawler concurrente
    async def _fetch_all_urls(self, urls: list[str]) -> dict[str, str]:
        import aiohttp
        results = {}
        if not urls:
            return results
        async with aiohttp.ClientSession() as session:
            tasks = [asyncio.create_task(self._fetch_url_text(session, url)) for url in urls]
            fetched_texts = await asyncio.gather(*tasks)
            for url, text in zip(urls, fetched_texts):
                if text:
                    results[url] = text
        return results

    # Helper para fragmentar texto en memoria
    def _chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
        chunks = []
        if not text:
            return chunks
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end].strip()
            if len(chunk) > 40:
                chunks.append(chunk)
            start += chunk_size - overlap
        return chunks

    # Helper de Re-ranking semántico
    def _rerank_chunks(self, query: str, chunks_with_metadata: list[dict], top_k: int = 6) -> list[dict]:
        if not chunks_with_metadata:
            return []

        cohere_key = os.getenv("COHERE_API_KEY")
        if not cohere_key:
            try:
                import streamlit as st
                cohere_key = st.secrets.get("COHERE_API_KEY", "")
            except Exception:
                pass

        ranked_all = []
        if cohere_key:
            try:
                import cohere
                co = cohere.Client(api_key=cohere_key)
                doc_texts = [c["text"] for c in chunks_with_metadata]
                response = co.rerank(
                    query=query,
                    documents=doc_texts,
                    top_n=len(doc_texts),
                    model="rerank-multilingual-v3.0"
                )
                for r in response.results:
                    ranked_all.append(chunks_with_metadata[r.index])
                print(f"  🎯 Cohere Rerank: Re-ordenados {len(doc_texts)} fragmentos")
            except Exception as e:
                print(f"  ⚠️ Error en Cohere Rerank ({e}). Usando fallback léxico...")
                ranked_all = []

        if not ranked_all:
            # Fallback léxico: coincidencia de términos
            query_words = set(w.lower() for w in query.split() if len(w) > 3)
            scored_chunks = []
            for c in chunks_with_metadata:
                score = sum(1 for w in query_words if w in c["text"].lower())
                scored_chunks.append((score, c))
            
            scored_chunks.sort(key=lambda x: x[0], reverse=True)
            ranked_all = [c for score, c in scored_chunks]

        # Aplicar filtro de diversidad: máximo 2 fragmentos por fuente (URL)
        ranked_diverse = []
        url_counts = {}
        for c in ranked_all:
            url = c.get("url")
            count = url_counts.get(url, 0)
            if count < 2:  # Permitir máximo 2 fragmentos de la misma URL
                ranked_diverse.append(c)
                url_counts[url] = count + 1
            if len(ranked_diverse) >= top_k:
                break
                
        # Si no completamos top_k por el filtro estricto, rellenar con los restantes
        if len(ranked_diverse) < top_k:
            for c in ranked_all:
                if c not in ranked_diverse:
                    ranked_diverse.append(c)
                if len(ranked_diverse) >= top_k:
                    break

        print(f"  🎯 Chunks seleccionados con diversidad: {len(ranked_diverse)}")
        return ranked_diverse

    async def buscar_en_google(self, claim: dict) -> dict:
        claim_text     = claim.get("text", "")
        category       = claim.get("category", "").lower()
        search_context = claim.get("search_context", "")

        if search_context:
            print(f"  📍 Contexto de anclaje: «{search_context}»")

        # 1. Query Rewriting dinámico
        queries_puras = self._reescribir_query_dinamica(claim_text, search_context=search_context)
        query_es      = queries_puras.get("query_es", claim_text[:60])
        query_en      = queries_puras.get("query_en", claim_text[:60])
        # query_ciencia: sin anclajes geo/temporales — para PubMed y Wikipedia
        query_ciencia = queries_puras.get("query_ciencia", query_en)

        # 2. Fact-Checks de Google
        factchecks = self._buscar_factchecks_google(query_es)

        # 3. Búsqueda DuckDuckGo
        print(f"  🔎 Buscando en la web: «{query_es}»")
        raw_web = self._buscar_web_duckduckgo(query_es, max_results=8)

        # Búsqueda complementaria con la afirmación original saneada para maximizar recall
        cleaned_claim = claim_text.strip()
        if cleaned_claim.startswith('"') and cleaned_claim.endswith('"'):
            cleaned_claim = cleaned_claim[1:-1].strip()
        if cleaned_claim.startswith('«') and cleaned_claim.endswith('»'):
            cleaned_claim = cleaned_claim[1:-1].strip()

        if cleaned_claim and cleaned_claim != query_es:
            print(f"  🔎 Búsqueda complementaria: «{cleaned_claim}»")
            raw_web_fallback = self._buscar_web_duckduckgo(cleaned_claim, max_results=8)
            # Combinar y desduplicar por URL
            urls_vistas = {r.get("href").lower() for r in raw_web if r.get("href")}
            for r in raw_web_fallback:
                url = r.get("href")
                if url and url.lower() not in urls_vistas:
                    raw_web.append(r)
                    urls_vistas.add(url.lower())

        web_results_raw = []
        for r in raw_web:
            url = r.get("href", "").lower()
            es_confiable = any(ext in url for ext in _DOMINIOS_CONFIABLES)
            if es_confiable or self._verificar_relevancia_texto(query_es, r) or self._verificar_relevancia_texto(cleaned_claim, r):
                web_results_raw.append(r)

        # Filtro semántico LLM sobre resultados web crudos (antes de descargar)
        web_results = self._filtrar_fuentes_semanticamente(claim_text, web_results_raw)

        # 4. PubMed si corresponde — usa query_ciencia (sin geo) para mejor recall académico
        pubmed_results = []
        if any(k in category for k in _CATEGORIAS_PUBMED):
            print(f"  📚 PubMed query: «{query_ciencia}»")
            pubmed_raw = self._buscar_pubmed(query_ciencia)
            # Aplicar el mismo filtro semántico que a las fuentes web:
            # un paper de PubMed irrelevante no debe tener slots garantizados.
            pubmed_results = self._filtrar_fuentes_semanticamente(claim_text, pubmed_raw)
            if len(pubmed_raw) != len(pubmed_results):
                print(f"  🧹 Filtro semántico PubMed: {len(pubmed_raw)} → {len(pubmed_results)} artículos pertinentes")

        # 5. Wikipedia: ES con query en español + EN con query_ciencia para salud/ciencia
        wikipedia_results = []
        wikipedia_results += self._buscar_wikipedia(query_es, max_results=2, lang="es")
        if any(k in category for k in _CATEGORIAS_PUBMED):
            wikipedia_results += self._buscar_wikipedia(query_ciencia, max_results=2, lang="en")

        # Chunks de PubMed construidos directamente desde el abstract (sin descarga web).
        # Se añaden primero para garantizar prioridad en el reranker.
        chunks_pubmed = []
        for r in pubmed_results:
            abstract = r.get("body", "").strip()
            url = r.get("href", "")
            title = r.get("title", "PubMed Paper")
            journal = r.get("journal", "")
            year = r.get("year", "")
            if not abstract:
                abstract = f"{title} — {journal} ({year})"
            for chunk in self._chunk_text(abstract, chunk_size=500, overlap=100):
                chunks_pubmed.append({
                    "text":   chunk,
                    "url":    url,
                    "title":  f"{title} ({journal} {year})".strip(),
                    "fuente": "PubMed",
                })

        # URLs a descargar: Wikipedia + web (PubMed ya no necesita descarga)
        urls_a_descargar = []
        url_metadata = {}
        for r in wikipedia_results:
            url = r.get("href")
            if url:
                urls_a_descargar.append(url)
                url_metadata[url] = {"title": r.get("title", "Wikipedia"), "fuente": "Wikipedia"}
        for r in web_results[:5]:
            url = r.get("href")
            if url:
                urls_a_descargar.append(url)
                url_metadata[url] = {"title": r.get("title", "Web"), "fuente": "Web"}

        # 5. Descarga asíncrona de páginas
        print(f"  📥 Descargando {len(urls_a_descargar)} fuentes en paralelo...")
        textos_descargados = await self._fetch_all_urls(urls_a_descargar)

        # 6. Fragmentación en memoria (Chunking) — Wikipedia + web descargados
        chunks_web = []
        for url, texto in textos_descargados.items():
            meta = url_metadata.get(url, {})
            chunks = self._chunk_text(texto, chunk_size=500, overlap=100)
            for c in chunks:
                chunks_web.append({
                    "text":   c,
                    "url":    url,
                    "title":  meta.get("title", "Fuentes"),
                    "fuente": meta.get("fuente", "Web"),
                })

        # 7. Re-ranking: PubMed tiene slots garantizados (prioridad científica)
        #    Se reservan hasta min(len(chunks_pubmed), 3) slots para PubMed,
        #    el resto se llena con los mejores chunks web/Wikipedia.
        print(f"  ⚖️ Filtrando y ordenando fragmentos en memoria (Reranking)...")
        MAX_SLOTS = 6
        slots_pubmed = min(len(chunks_pubmed), 3)
        slots_web    = MAX_SLOTS - slots_pubmed

        mejores_pubmed = self._rerank_chunks(query_es, chunks_pubmed, top_k=slots_pubmed)
        mejores_web    = self._rerank_chunks(query_es, chunks_web, top_k=slots_web)

        # PubMed va primero para que el LLM los vea con máxima prioridad
        chunks_filtrados = mejores_pubmed + mejores_web

        return {
            "query_web":   query_es,
            "factchecks":  factchecks,
            "web_results": chunks_filtrados,
        }

    async def contrastar_veredicto(self, claim: dict, evidencias: dict) -> dict:
        claim_text     = claim.get("text", "")
        category       = claim.get("category", "General")
        why_verifiable = claim.get("why_verifiable", "Verificar la veracidad de la afirmación.")

        factchecks = evidencias.get("factchecks", []) if isinstance(evidencias, dict) else []
        web_chunks = evidencias.get("web_results", []) if isinstance(evidencias, dict) else []

        # -----------------------------------------------------------------------
        # Construir mapa de fuentes numeradas: idx → {url, title, text}
        # Cada fuente recibe un identificador [F1], [F2], ... para citas literales.
        # -----------------------------------------------------------------------
        fuentes_numeradas: dict[int, dict] = {}
        idx = 1
        context_parts = []

        # -- Fact-checks oficiales --
        bloque_fc_lines = []
        for item in factchecks[:3]:
            try:
                rev    = item["claimReview"][0]
                nombre = rev["publisher"]["name"]
                rating = rev["textualRating"]
                url    = rev.get("url", "")
                titulo = item.get("text", "")
                texto_fc = f"{nombre} califica como «{rating}» la afirmación: {titulo}"
                fuentes_numeradas[idx] = {"url": url, "title": nombre, "text": texto_fc}
                bloque_fc_lines.append(f"  [F{idx}] {nombre} → «{rating}» — {titulo}  ({url})")
                idx += 1
            except (KeyError, IndexError):
                continue

        if bloque_fc_lines:
            context_parts.append(
                "=== VERIFICACIONES DE FACT-CHECKERS PROFESIONALES ===\n" +
                "\n".join(bloque_fc_lines)
            )

        # -- Fragmentos Web, Wikipedia y PubMed (Re-rankeados) --
        bloque_web_lines = []
        urls_vistas_ctx: set[str] = set()

        for c in web_chunks:
            title = c.get("title", "").strip()
            body  = c.get("text", "").strip()
            url   = c.get("url", "")
            fuente_tipo = c.get("fuente", "Web")
            if not url or not title or not body:
                continue
            fuentes_numeradas[idx] = {"url": url, "title": title, "text": body, "fuente": fuente_tipo}
            bloque_web_lines.append(f"  [F{idx}] {title} ({fuente_tipo}) — {url}\n    {body}")
            urls_vistas_ctx.add(url)
            idx += 1

        if bloque_web_lines:
            context_parts.append(
                "=== FRAGMENTOS DE EVIDENCIA EN MEMORIA ===\n" +
                "\n\n".join(bloque_web_lines)
            )

        todas_fuentes = [
            {"fuente": v["title"], "url": v["url"]}
            for v in fuentes_numeradas.values()
            if v.get("url")
        ]

        base_vars = {
            "claim_text":     claim_text,
            "category":       category,
            "why_verifiable": why_verifiable,
            "search_context": claim.get("search_context", ""),
        }

        # -----------------------------------------------------------------------
        # Sin fuentes: prompt de conocimiento general, confianza siempre BAJO
        # -----------------------------------------------------------------------
        if not context_parts:
            prompt_str = _PROMPT_SIN_FUENTES.format(**base_vars)
            try:
                if self.connector is not None:
                    print(f"🤖 Contrastando veredicto (sin fuentes) usando Instructor: {self.connector.model_name}")
                    response_obj = self.connector.generate_structured(prompt_str, VeredictoEstructurado)
                else:
                    print("🤖 Contrastando veredicto (sin fuentes) usando ChatOllama local (Llama3)")
                    chain = _PROMPT_SIN_FUENTES | self.llm
                    res = chain.invoke(base_vars)
                    return {"analisis": res.content, "urls": []}

                analisis_formateado = (
                    f"**Veredicto:** {response_obj.veredicto}\n"
                    f"**Justificacion:** {response_obj.justificacion}\n"
                    f"**Nivel de confianza:** {response_obj.nivel_confianza}"
                )
                return {"analisis": analisis_formateado, "urls": []}
            except Exception as e:
                print(f"  ⚠️ Error de síntesis sin fuentes: {e}")
                return {
                    "analisis": "**Veredicto:** INDETERMINADO\n**Justificacion:** Error en el proceso de verificación.",
                    "urls": [],
                }

        # -----------------------------------------------------------------------
        # Con fuentes: síntesis estructurada con retry (máx. 2 reintentos)
        # -----------------------------------------------------------------------
        context_str = "\n\n".join(context_parts)
        prompt_str  = _PROMPT_VERIFICAR.format(**base_vars, context=context_str)
        response_obj = None
        MAX_REINTENTOS = 2

        _VEREDICTOS_VALIDOS = {"CIERTO", "FALSO", "ENGAÑOSO", "INDETERMINADO"}

        for intento in range(1, MAX_REINTENTOS + 2):
            try:
                if self.connector is not None:
                    print(f"🤖 Contrastando veredicto usando Instructor: {self.connector.model_name} (intento {intento})")
                    response_obj = self.connector.generate_structured(prompt_str, VeredictoEstructurado)
                else:
                    print(f"🤖 Contrastando veredicto usando ChatOllama local (Llama3) (intento {intento})")
                    chain = _PROMPT_VERIFICAR | self.llm
                    res = chain.invoke({**base_vars, "context": context_str})
                    return {"analisis": res.content, "urls": todas_fuentes}

                # Validar que el LLM haya rellenado los campos obligatorios
                veredicto_norm = (response_obj.veredicto or "").strip().upper()
                if veredicto_norm not in _VEREDICTOS_VALIDOS or not (response_obj.justificacion or "").strip():
                    raise ValueError(f"Campos vacíos o veredicto inválido: '{response_obj.veredicto}'")
                response_obj.veredicto = veredicto_norm
                break  # éxito
            except Exception as e:
                print(f"  ⚠️ Error de síntesis estructurada (intento {intento}/{MAX_REINTENTOS + 1}): {e}")
                if intento > MAX_REINTENTOS:
                    return {
                        "analisis": "**Veredicto:** INDETERMINADO\n**Justificacion:** Error en el proceso de contraste semántico.",
                        "urls": todas_fuentes,
                    }
                import time
                time.sleep(2 ** intento)  # backoff exponencial: 2s, 4s

        if response_obj is None:
            return {
                "analisis": "**Veredicto:** INDETERMINADO\n**Justificacion:** Error inesperado en la síntesis.",
                "urls": todas_fuentes,
            }

        # -----------------------------------------------------------------------
        # Post-proceso: validar citas y filtrar URLs a solo las fuentes citadas
        # -----------------------------------------------------------------------
        citas_raw      = response_obj.citas or []
        citas_validas  = self._validar_citas(citas_raw, fuentes_numeradas)
        indices_usados = [i for i in (response_obj.indices_fuentes or []) if i in fuentes_numeradas]

        # Si el LLM no indicó índices, inferirlos a partir de las citas validadas
        if not indices_usados and citas_validas:
            import re
            for cita in citas_validas:
                m = re.match(r'^\[F(\d+)\]', cita.strip())
                if m:
                    idx_c = int(m.group(1))
                    if idx_c in fuentes_numeradas and idx_c not in indices_usados:
                        indices_usados.append(idx_c)

        # URLs trazadas: solo las fuentes realmente usadas, deduplicadas por URL
        def _dedup_urls(lista: list[dict]) -> list[dict]:
            seen: set[str] = set()
            result = []
            for item in lista:
                u = item.get("url", "")
                if u and u not in seen:
                    seen.add(u)
                    result.append(item)
            return result

        if indices_usados:
            urls_trazadas = _dedup_urls([
                {"fuente": fuentes_numeradas[i]["title"], "url": fuentes_numeradas[i]["url"]}
                for i in sorted(indices_usados)
                if fuentes_numeradas[i].get("url")
            ])
        else:
            urls_trazadas = _dedup_urls(todas_fuentes)

        # Formatear salida final
        analisis_formateado = (
            f"**Veredicto:** {response_obj.veredicto}\n"
            f"**Justificacion:** {response_obj.justificacion}\n"
            f"**Nivel de confianza:** {response_obj.nivel_confianza}"
        )
        if citas_validas:
            analisis_formateado += "\n\n**Citas de las fuentes:**\n" + "\n".join(
                f'- *"{c}"*' for c in citas_validas
            )
        elif citas_raw:
            # Hubo citas pero no superaron la validación — informar sin mostrarlas
            print(f"  ⚠️ {len(citas_raw)} cita(s) descartada(s) por validación léxica.")

        return {"analisis": analisis_formateado, "urls": urls_trazadas}

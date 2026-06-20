"""
ollama_connector.py — Conector para modelos locales via Ollama (Llama 3, Mistral, etc.)

Refactoriza la lógica de ChatOllama que ya usas en extractor.py y checker.py
hacia la interfaz común BaseLLMConnector.
"""

from .base import BaseLLMConnector, LLMResponse


class OllamaConnector(BaseLLMConnector):
    """
    Conector para modelos locales ejecutados con Ollama.
    Requiere tener Ollama corriendo: `ollama serve`

    Uso:
        connector = OllamaConnector(model_name="llama3")
        response = connector.generate("Extrae afirmaciones de: ...")
    """

    def __init__(self, model_name: str = "llama3", temperature: float = 0.0):
        super().__init__(model_name=model_name, temperature=temperature)

    def _call_api(self, prompt: str) -> LLMResponse:
        # Import aquí para no fallar si ollama no está instalado
        from langchain_ollama import ChatOllama

        llm = ChatOllama(model=self.model_name, temperature=self.temperature)
        result = llm.invoke(prompt)

        usage = getattr(result, "usage_metadata", {}) or {}
        input_tokens = usage.get("input_tokens") or result.response_metadata.get("prompt_eval_count")
        output_tokens = usage.get("output_tokens") or result.response_metadata.get("eval_count")

        return LLMResponse(
            content=result.content,
            model_name=self.model_name,
            latency_ms=0.0,  # Se sobreescribe en generate()
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def _call_api_structured(self, prompt: str, response_model):
        from openai import OpenAI
        import json
        import re
        from pydantic import BaseModel

        # Ollama expone un endpoint compatible con OpenAI en http://localhost:11434/v1
        client = OpenAI(
            base_url="http://localhost:11434/v1",
            api_key="ollama",  # requerido por el cliente de OpenAI
        )
        
        # 1. Generar representación textual del esquema Pydantic para guiar al modelo local
        def get_schema_instruction(model) -> str:
            schema_lines = []
            def process_model(m, indent=""):
                for name, field in m.model_fields.items():
                    desc = field.description or ""
                    annotation = field.annotation
                    origin = getattr(annotation, "__origin__", None)
                    args = getattr(annotation, "__args__", None)
                    
                    if origin is list and args and isinstance(args[0], type) and issubclass(args[0], BaseModel):
                        schema_lines.append(f'{indent}- "{name}": [')
                        process_model(args[0], indent + "  ")
                        schema_lines.append(f'{indent}  (lista de objetos con esta estructura)]')
                    elif isinstance(annotation, type) and issubclass(annotation, BaseModel):
                        schema_lines.append(f'{indent}- "{name}": {{')
                        process_model(annotation, indent + "  ")
                        schema_lines.append(f'{indent}}}')
                    else:
                        type_name = getattr(annotation, "__name__", str(annotation))
                        schema_lines.append(f'{indent}- "{name}": {desc} (Tipo esperado: {type_name})')
            process_model(model)
            return "\n".join(schema_lines)

        schema_str = get_schema_instruction(response_model)
        
        system_prompt = (
            "Eres un extractor de datos estructurados de alta precisión para un sistema de Fact-Checking.\n"
            "Tu única tarea es analizar la petición del usuario y generar un objeto JSON crudo "
            "que contenga exactamente las siguientes claves y estructuras:\n\n"
            f"{schema_str}\n\n"
            "REGLAS CRÍTICAS DE SEGURIDAD Y FIABILIDAD:\n"
            "1. Queda terminantemente PROHIBIDO copiar los textos de descripción o instrucciones de los campos del esquema "
            "en los valores del JSON. Debes generar tus propios valores y análisis basados exclusivamente en el texto de entrada.\n"
            "   - Por ejemplo, bajo la clave 'justificacion' NUNCA escribas la frase 'Explicación concisa...' ni nada similar. Escribe la justificación real redactada por ti.\n"
            "   - Bajo la clave 'citas' NUNCA escribas frases genéricas como 'Cita textual...' o 'Cita 1', 'Cita 2'. Escribe citas textuales reales del texto de entrada, o una lista vacía [] si no hay.\n"
            "2. El resultado debe ser un JSON válido. No incluyas comentarios, texto explicativo ni formato markdown fuera del JSON.\n"
            "3. Si no hay citas reales en las evidencias, deja el campo de citas como una lista vacía []."
        )

        # Separar System/Human si viene formateado de LangChain ChatPromptTemplate
        user_content = prompt
        eval_system_content = ""
        
        if "System:" in prompt and "Human:" in prompt:
            parts = prompt.split("Human:", 1)
            sys_part = parts[0].replace("System:", "").strip()
            user_part = parts[1].strip()
            eval_system_content = sys_part
            user_content = user_part

        final_system_prompt = system_prompt
        if eval_system_content:
            final_system_prompt += f"\n\nINSTRUCCIONES ADICIONALES DE ANÁLISIS Y FIABILIDAD:\n{eval_system_content}"

        response = client.chat.completions.create(
            model=self.model_name,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": final_system_prompt},
                {"role": "user", "content": user_content}
            ],
        )
        
        raw_content = response.choices[0].message.content
        if not raw_content:
            raise ValueError("Ollama devolvió una respuesta vacía.")
            
        # Limpiar posibles bloques de código de markdown
        cleaned = raw_content.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\n", "", cleaned)
            cleaned = re.sub(r"\n```$", "", cleaned)
            cleaned = cleaned.strip()
            
        # Cargar JSON
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as e:
            m = re.search(r"(\{.*\})", cleaned, re.DOTALL)
            if m:
                try:
                    data = json.loads(m.group(1))
                except Exception:
                    raise e
            else:
                raise e

        # Obtener los nombres de los campos esperados
        field_names = set(response_model.model_fields.keys())

        # Buscar recursivamente el diccionario que contiene los campos del modelo
        def find_target_dict(d):
            if not isinstance(d, dict):
                return None
            
            # Limpiar llaves para comparar de forma flexible
            def clean_key(k):
                k = str(k).lower().strip()
                for src, dest in [("á", "a"), ("é", "e"), ("í", "i"), ("ó", "o"), ("ú", "u"), ("ñ", "n")]:
                    k = k.replace(src, dest)
                return re.sub(r"[\s_-]", "", k)
                
            cleaned_expected = {clean_key(f) for f in field_names}
            
            # Mapeos especiales comunes para el TFM
            special_mappings = {
                "nivelconfianza": "nivel_confianza",
                "niveldeconfianza": "nivel_confianza",
                "confianza": "nivel_confianza",
                "justificacion": "justificacion",
                "citas": "citas",
                "cita": "citas",
                "veredicto": "veredicto",
                "claims": "claims",
                "claim": "text",
                "text": "text",
                "category": "category",
                "whyverifiable": "why_verifiable",
                "why_verifiable": "why_verifiable",
                "searchcontext": "search_context",
                "search_context": "search_context"
            }
            
            d_cleaned_keys = {clean_key(k) for k in d.keys()}
            
            # Ver si hay solapamiento directo
            overlap = cleaned_expected.intersection(d_cleaned_keys)
            if not overlap:
                # Ver si hay solapamiento a través de special_mappings
                mapped_keys = {special_mappings[ck] for ck in d_cleaned_keys if ck in special_mappings}
                overlap = field_names.intersection(mapped_keys)
                
            if len(overlap) > 0:
                return d
                
            # Si no, buscar en las subclaves
            for val in d.values():
                if isinstance(val, dict):
                    res = find_target_dict(val)
                    if res is not None:
                        return res
            return None

        # Normalizar claves del diccionario candidato
        def normalize_dict_keys(d, expected_fields):
            normalized = {}
            
            def clean_key(k):
                k = str(k).lower().strip()
                for src, dest in [("á", "a"), ("é", "e"), ("í", "i"), ("ó", "o"), ("ú", "u"), ("ñ", "n")]:
                    k = k.replace(src, dest)
                return re.sub(r"[\s_-]", "", k)
                
            cleaned_expected = {clean_key(f): f for f in expected_fields}
            
            special_mappings = {
                "nivelconfianza": "nivel_confianza",
                "niveldeconfianza": "nivel_confianza",
                "confianza": "nivel_confianza",
                "justificacion": "justificacion",
                "citas": "citas",
                "cita": "citas",
                "veredicto": "veredicto",
                "claims": "claims",
                "claim": "text",
                "text": "text",
                "category": "category",
                "whyverifiable": "why_verifiable",
                "why_verifiable": "why_verifiable",
                "searchcontext": "search_context",
                "search_context": "search_context"
            }
            
            for k, v in d.items():
                ck = clean_key(k)
                if ck in special_mappings and special_mappings[ck] in expected_fields:
                    normalized[special_mappings[ck]] = v
                elif ck in cleaned_expected:
                    normalized[cleaned_expected[ck]] = v
                else:
                    normalized[k] = v
            return normalized

        target_dict = find_target_dict(data)
        if target_dict is None:
            target_dict = data
            
        normalized_dict = normalize_dict_keys(target_dict, field_names)
        
        # Rellenar campos faltantes con valores por defecto si no existen
        for name, field in response_model.model_fields.items():
            if name not in normalized_dict:
                annotation = field.annotation
                if annotation is list or getattr(annotation, "__origin__", None) is list:
                    normalized_dict[name] = []
                elif annotation is dict or getattr(annotation, "__origin__", None) is dict:
                    normalized_dict[name] = {}
                elif annotation is int:
                    normalized_dict[name] = 0
                elif annotation is float:
                    normalized_dict[name] = 0.0
                elif annotation is bool:
                    normalized_dict[name] = False
                else:
                    normalized_dict[name] = ""
                    
        # Instanciar el modelo de Pydantic
        return response_model.model_validate(normalized_dict)

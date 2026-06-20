"""
gemini_connector.py — Conector para Google Gemini via google-generativeai.
Capa gratuita: gemini-1.5-flash (Google AI Studio).
API Key: variable de entorno GEMINI_API_KEY o st.secrets["GEMINI_API_KEY"].
"""

from .base import BaseLLMConnector, LLMResponse


class GeminiConnector(BaseLLMConnector):
    """
    Conector para modelos Gemini de Google (capa gratuita de AI Studio).

    Uso:
        connector = GeminiConnector(model_name="gemini-1.5-flash")
        response = connector.generate("Extrae afirmaciones de: ...")
    """

    def __init__(self, model_name: str = "gemini-1.5-flash", temperature: float = 0.0):
        super().__init__(model_name=model_name, temperature=temperature)

    def _call_api(self, prompt: str) -> LLMResponse:
        import google.generativeai as genai
        import config

        api_key = config.GEMINI_API_KEY
        if not api_key:
            try:
                import streamlit as st
                api_key = st.secrets.get("GEMINI_API_KEY", "")
            except Exception:
                pass

        genai.configure(api_key=api_key)

        generation_config = genai.GenerationConfig(temperature=self.temperature)
        model = genai.GenerativeModel(
            model_name=self.model_name,
            generation_config=generation_config,
        )
        response = model.generate_content(prompt)

        usage = getattr(response, "usage_metadata", None)
        input_tokens  = getattr(usage, "prompt_token_count",     None)
        output_tokens = getattr(usage, "candidates_token_count", None)

        return LLMResponse(
            content=response.text,
            model_name=self.model_name,
            latency_ms=0.0,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def _call_api_structured(self, prompt: str, response_model):
        import instructor
        import google.generativeai as genai
        import config

        api_key = config.GEMINI_API_KEY
        if not api_key:
            try:
                import streamlit as st
                api_key = st.secrets.get("GEMINI_API_KEY", "")
            except Exception:
                pass

        genai.configure(api_key=api_key)
        client = instructor.from_gemini(
            client=genai.GenerativeModel(
                model_name=self.model_name,
                generation_config=genai.GenerationConfig(temperature=self.temperature),
            ),
            mode=instructor.Mode.GEMINI_JSON,
        )
        return client.chat.completions.create(
            response_model=response_model,
            messages=[{"role": "user", "content": prompt}],
        )


"""
openai_connector.py — Conector para la API de OpenAI y proveedores compatibles (Groq).
"""

from .base import BaseLLMConnector, LLMResponse
import config


class OpenAIConnector(BaseLLMConnector):
    """
    Conector para OpenAI y cualquier proveedor con API compatible (Groq, etc.).

    Uso estándar (OpenAI):
        connector = OpenAIConnector(model_name="gpt-4o-mini")

    Uso con Groq (API compatible OpenAI, capa gratuita):
        connector = OpenAIConnector(
            model_name="llama-3.1-70b-versatile",
            base_url="https://api.groq.com/openai/v1",
            api_key=config.GROQ_API_KEY,
        )
    """

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        temperature: float = 0.0,
        base_url: str = None,
        api_key: str = None,
    ):
        super().__init__(model_name=model_name, temperature=temperature)
        self.base_url = base_url
        self._api_key = api_key

    def _call_api(self, prompt: str) -> LLMResponse:
        from openai import OpenAI

        key = self._api_key or config.OPENAI_API_KEY
        client_kwargs = {"api_key": key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url

        client = OpenAI(**client_kwargs)
        completion = client.chat.completions.create(
            model=self.model_name,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        message = completion.choices[0].message

        return LLMResponse(
            content=message.content or "",
            model_name=self.model_name,
            latency_ms=0.0,
            input_tokens=completion.usage.prompt_tokens if completion.usage else None,
            output_tokens=completion.usage.completion_tokens if completion.usage else None,
        )

    def _call_api_structured(self, prompt: str, response_model):
        import instructor
        from openai import OpenAI

        key = self._api_key or config.OPENAI_API_KEY
        client_kwargs = {"api_key": key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url

        client = instructor.from_openai(OpenAI(**client_kwargs))
        return client.chat.completions.create(
            model=self.model_name,
            temperature=self.temperature,
            response_model=response_model,
            messages=[{"role": "user", "content": prompt}],
        )


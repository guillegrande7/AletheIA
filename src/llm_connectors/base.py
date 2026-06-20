"""
base.py — Clase abstracta para todos los conectores LLM.

Cada conector (OpenAI, Ollama, Gemini...) hereda de BaseLLMConnector
e implementa el método `generate`. El resto del sistema (extractor, checker)
solo habla con esta interfaz, lo que permite intercambiar modelos sin tocar
nada más — clave para la comparativa del TFM.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Type
from pydantic import BaseModel
import time


@dataclass
class LLMResponse:
    """Respuesta estandarizada de cualquier LLM."""
    content: str
    model_name: str
    latency_ms: float              # Tiempo de respuesta en milisegundos
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    error: Optional[str] = None    # Si hubo error, aquí se registra


class BaseLLMConnector(ABC):
    """
    Interfaz común para todos los conectores de LLM.

    Uso:
        connector = OpenAIConnector(model="gpt-4o-mini")
        response = connector.generate("¿Es cierto que...?")
        print(response.content, response.latency_ms)
    """

    def __init__(self, model_name: str, temperature: float = 0.0):
        self.model_name = model_name
        self.temperature = temperature
        self.responses = []

    @abstractmethod
    def _call_api(self, prompt: str) -> LLMResponse:
        """Implementación específica de cada proveedor. No llamar directamente."""
        ...

    @abstractmethod
    def _call_api_structured(self, prompt: str, response_model: Type[BaseModel]) -> BaseModel:
        """Implementación estructurada específica de cada proveedor. No llamar directamente."""
        ...

    def generate(self, prompt: str) -> LLMResponse:
        """
        Llama al LLM y devuelve un LLMResponse con métricas.
        Mide la latencia automáticamente.
        """
        start = time.perf_counter()
        try:
            response = self._call_api(prompt)
            response.latency_ms = (time.perf_counter() - start) * 1000
            self.responses.append(response)
            return response
        except Exception as e:
            err_resp = LLMResponse(
                content="",
                model_name=self.model_name,
                latency_ms=(time.perf_counter() - start) * 1000,
                error=str(e)
            )
            self.responses.append(err_resp)
            return err_resp

    def generate_structured(self, prompt: str, response_model: Type[BaseModel]) -> BaseModel:
        """
        Llama al LLM esperando un output estructurado validado por Pydantic/Instructor.
        Mide la latencia y registra la respuesta.
        """
        start = time.perf_counter()
        try:
            response_obj = self._call_api_structured(prompt, response_model)
            latency = (time.perf_counter() - start) * 1000
            
            # Serializamos el objeto Pydantic a string JSON para guardarlo en el historial de responses
            import json
            if hasattr(response_obj, "model_dump_json"):
                content_str = response_obj.model_dump_json()
            elif hasattr(response_obj, "json"):
                content_str = response_obj.json()
            else:
                content_str = str(response_obj)
                
            self.responses.append(LLMResponse(
                content=content_str,
                model_name=self.model_name,
                latency_ms=latency,
            ))
            return response_obj
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000
            err_resp = LLMResponse(
                content="",
                model_name=self.model_name,
                latency_ms=latency,
                error=str(e)
            )
            self.responses.append(err_resp)
            raise e

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model='{self.model_name}')"


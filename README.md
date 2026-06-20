# ⚖️ AletheIA: Plataforma de Auditoría Semántica y Verificación de Hechos (Fact-Checking RAG)

AletheIA es una plataforma académica de verificación automática de hechos (*fact-checking*) y auditoría semántica orientada al análisis de discursos multimedia (YouTube, Instagram, TikTok o archivos locales) de influencers.

Este proyecto forma parte de la tesis del **Máster Universitario en Inteligencia Artificial Apliada (MUIAA)** y compara el desempeño de múltiples modelos de lenguaje (LLMs) y técnicas de recuperación en tareas RAG (*Retrieval-Augmented Generation*) aplicadas a la verificación periodística y científica.

---

## 🎯 Características Principales

*   🎙️ **Transcripción Inteligente**: Descarga de audio desde enlaces (YouTube, TikTok, Instagram) mediante `yt-dlp` y conversión local a texto con **OpenAI Whisper (modelo `base`)**, aplicando un corrector fonético guiado por LLM.
*   🔬 **Extracción Estructurada de Hechos**: Aislamiento de afirmaciones falsificables y atómicas mediante esquemas de Pydantic (`structured outputs`), asociando el contexto geográfico y temporal global del discurso.
*   🔍 **Pipeline de Recuperación Híbrido (Multi-Source RAG)**:
    *   **Google Fact Check API**: Para identificar desinformación viral previamente desmentida.
    *   **PubMed (E-Utilities)**: Recuperación directa de abstracts de literatura clínica y biomédica revisada por pares (para claims de salud).
    *   **Wikipedia API**: Definiciones y contexto global enciclopédico.
    *   **DuckDuckGo Search**: Crawling web de amplio espectro, extrayendo texto limpio con la librería `trafilatura`.
*   🎯 **Reranking Semántico y Diversidad**: Ordenación de evidencias mediante **Cohere Multilingual Rerank v3**, aplicando filtros de diversidad de fuentes para evitar monopolio informativo.
*   🛡️ **Motor de Síntesis Lógica**: Evaluación contrastiva de veracidad bajo reglas estrictas (Alineación de entidades, Citas verbatim obligatorias para evitar alucinaciones, y Coherencia Booleana).
*   💻 **Workspace Streamlit Profesional**: Dashboard completo con registro de analistas, historial persistente en JSON, analíticas mediante Altair y generación de informes ejecutivos descargables en PDF.

---

## 🏗️ Arquitectura del Sistema

```mermaid
graph TD
    A[Discurso Multimedia / Texto] --> B(yt-dlp + Whisper base)
    B -->|Transcripción| C(Corrector Fonético LLM)
    C -->|Texto Saneado| D(Extractor de Afirmaciones Pydantic)
    D -->|Claims con Contexto| E(Query Rewriter Multilingüe)
    
    E -->|Queries ES/EN| F[Buscador RAG Multi-Fuente]
    F --> F1[Google Fact Check API]
    F --> F2[DuckDuckGo Web + Trafilatura]
    F --> F3[PubMed E-Utilities Abstracts]
    F --> F4[Wikipedia API]
    
    F1 & F2 & F3 & F4 --> G(Filtro de Relevancia Semántica)
    G --> H(Cohere Multilingual Reranker v3)
    H -->|Evidencias Curadas| I(Verificador Lógico & Validador de Citas)
    I -->|Veredicto y Citas Verbatim| J[Informe Markdown & PDF]
    J --> K[Streamlit App / CLI / Suite de Evaluación]
```

---

## 📁 Estructura del Proyecto

*   [`app/app.py`]: Interfaz gráfica interactiva y servidor de Streamlit.
*   [`main.py`]: Pipeline ejecutable por línea de comandos (CLI).
*   [`config.py`]: Módulo centralizado de carga de configuraciones y variables de entorno.
*   [`src/`]:
    *   [`src/transcriptor.py`]: Descarga, conversión y transcripción multimedia con Whisper.
    *   [`src/extractor.py`]: Extracción Pydantic estructurada de claims.
    *   [`src/checker.py`]: Orquestador de búsquedas RAG, reescritura de queries, filtrado y convalidación de citas.
    *   [`src/llm_connectors/`]: Conectores unificados para Ollama (Llama 3 y Mistral locales), OpenAI (y APIs compatibles como Groq) y Google Gemini.
*   [`pruebas/`]:
    *   [`pruebas/evaluador.py`](file:///Users/guillermogrande/Documents/MUIAA/AletheIA/pruebas/evaluador.py): Suite de evaluación de exactitud de veredictos y métricas RAGAS.
    *   `pruebas/golden_dataset.json`: Dataset curado con ground truth académica para testing offline.

---

## 🛠️ Requisitos e Instalación

### 1. Dependencias del Sistema

Este pipeline requiere de **FFmpeg** instalado en el sistema operativo para poder realizar el procesamiento de audio de Whisper y las descargas de `yt-dlp`.

*   **En macOS** (usando Homebrew):
    ```bash
    brew install ffmpeg
    ```
*   **En Debian/Ubuntu Linux**:
    ```bash
    sudo apt update && sudo apt install -y ffmpeg
    ```

### 2. Configurar el Entorno Python

1.  Clonar el repositorio y situarse en la raíz del proyecto:
    ```bash
    git clone <url-repositorio> AletheIA
    cd AletheIA
    ```
2.  Crear y activar un entorno virtual de Python:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```
3.  Instalar las dependencias listadas en el proyecto:
    ```bash
    pip install --upgrade pip
    pip install -r requirements.txt
    ```

### 3. Configurar Modelos Locales (Ollama)

Por defecto, el pipeline de contingencia offline permite contar con una instancia local de **Ollama** ejecutando **Llama 3** y/o **Mistral**.

1.  Instalar Ollama siguiendo su guía oficial.
2.  Iniciar el servicio local de Ollama:
    ```bash
    ollama serve
    ```
3.  Descargar los modelos locales en otra terminal:
    ```bash
    # Para usar Llama 3
    ollama pull llama3

    # Para usar Mistral
    ollama pull mistral
    ```

### 4. Variables de Entorno (`.env`)

Crea un archivo `.env` en la raíz del proyecto para alojar tus credenciales. Puedes guiarte del siguiente bloque:

```env
# API Key de Google Fact Check (Obligatoria para la búsqueda de fact-checks virales)
GOOGLE_FACTCHECK_API_KEY=tu_google_api_key_aqui

# API Key de Cohere (Altamente recomendable para activar Rerank Multilingüe v3)
COHERE_API_KEY=tu_cohere_api_key_aqui

# Conectores de APIs Comerciales/Externas (Opcional, para conmutar modelos en app y evaluación)
OPENAI_API_KEY=tu_openai_key_aqui
GEMINI_API_KEY=tu_gemini_key_aqui
GROQ_API_KEY=tu_groq_key_aqui
```

---

## 🚀 Ejecución y Uso

### 1. Aplicación Web Interactiva (Streamlit)

La interfaz gráfica permite registrarse como analista, ingresar videos, visualizar la transcripción en vivo, ver gráficos de la distribución de veracidad y descargar reportes PDF.

Para lanzar la aplicación:
```bash
streamlit run app/app.py
```
*La app se abrirá en `http://localhost:8501`*. En el primer acceso, introduce cualquier usuario y contraseña; el sistema creará tu cuenta analítica automáticamente y la persistirá localmente en tu base de datos de auditoría.

### 2. Ejecución por CLI (Prueba Rápida)

Para probar el pipeline completo sobre un texto predefinido directamente desde la terminal:
```bash
python main.py
```
El reporte detallado en Markdown se guardará en `data/processed/reporte_[timestamp].md`.

### 3. Suite de Evaluación (Ragas + Clasificación)

El script [`pruebas/evaluador.py`] permite medir cuantitativamente la fiabilidad de las respuestas utilizando métricas de Ragas (Faithfulness, Context Precision y Context Recall) y evaluar métricas tradicionales de clasificación (F1-score, Precision y Recall) comparando los resultados contra el `golden_dataset.json`.

Ejecutar la suite de evaluación con Gemini:
```bash
python pruebas/evaluador.py --model "Gemini 2.5 Flash (Google)" --limit 10
```

*   `--model`: Selecciona el modelo del pipeline (`"Llama 3 (Local)"`, `"Llama 3.3 70B (Groq)"`, `"Gemini 2.5 Flash (Google)"`).
*   `--limit`: Limita la prueba a las primeras $N$ afirmaciones del dataset (útil para ahorrar tokens).
*   `--skip-ragas`: Evalúa únicamente la clasificación de veredictos, omitiendo Ragas para agilizar tiempos de respuesta.
*   `--dataset`: Nombre de la base de pruebas (por defecto `golden_dataset.json`).

Al terminar, se imprimirá un reporte en consola y se guardará un JSON completo en `pruebas/resultados_evaluacion.json`.

---

## 🛡️ Criterios de Evaluación del Veredicto

El motor de síntesis de AletheIA evalúa las afirmaciones basándose en 4 veredictos normalizados:

1.  🔴 **FALSO**: Las evidencias refutan de forma explícita el claim, o bien hay ausencia total de sustento empírico en bases de datos autorizadas (ej. falsos remedios médicos sin mención en PubMed).
2.  🟢 **CIERTO**: Evidencias confiables del mismo marco espacio-temporal respaldan e interactúan de manera exacta con el claim.
3.  🟡 **ENGAÑOSO**: Se distorsionan cifras, se extrapolan correlaciones débiles o el claim utiliza adjetivos universales de forma categórica que las fuentes no respaldan al 100%.
4.  ⚪ **INDETERMINADO**: Existe un silencio informativo completo, o las fuentes no corresponden al territorio o marco temporal de análisis, o las contradicciones entre fuentes del mismo nivel de autoridad son irresolubles.

import yt_dlp
import os
import uuid
import glob


_WHISPER_MODEL = None

def _obtener_modelo_whisper():
    """Carga y cachea el modelo base de Whisper en memoria (Lazy Load)."""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        import whisper
        print("🎙️ Whisper: Cargando modelo 'base' en memoria (solo la primera vez)...")
        _WHISPER_MODEL = whisper.load_model("base")
    return _WHISPER_MODEL


def _corregir_transcripcion(texto: str, connector = None) -> str:
    """
    Pasa la transcripción de Whisper por un LLM para corregir errores fonéticos obvios
    (ej: 'bubo' → 'huevo') sin cambiar el significado ni el contenido.
    Si el LLM falla o altera demasiado el texto, devuelve el original.
    """
    try:
        prompt_content = (
            "Eres un corrector de transcripciones automaticas en espanol.\n"
            "El texto fue generado por reconocimiento de voz (Whisper) y puede contener "
            "palabras que suenan parecido a la original pero no tienen sentido en contexto.\n\n"
            "REGLAS ESTRICTAS:\n"
            "- Corrige UNICAMENTE palabras que claramente no tienen sentido en su contexto "
            "y que son probablemente un error fonetico del transcriptor.\n"
            "- NO cambies el significado, NO parafrasees, NO resumas, NO elimines contenido.\n"
            "- NO corrijas afirmaciones aunque sean cientificamente incorrectas: eso no es tu trabajo.\n"
            "- Devuelve el texto completo corregido, sin explicaciones ni comentarios previos.\n\n"
            "EJEMPLO:\n"
            "  Entrada:  'el bubo hervido es la mejor opcion para perder grasa'\n"
            "  Salida:   'el huevo hervido es la mejor opcion para perder grasa'\n"
            "  Razon:    'bubo' no tiene sentido en contexto de nutricion; 'huevo' es foneticamante similar y coherente.\n\n"
            f"Corrige la siguiente entrada:\n{texto}"
        )

        if connector is not None:
            # Usamos el conector unificado pasado por parámetro
            print(f"🤖 Corrección de transcripción usando conector: {connector.model_name}")
            result = connector.generate(prompt_content)
            if result.error:
                print(f"  ⚠️ Error en conector al corregir transcripción: {result.error}")
                return texto
            corregido = result.content.strip()
        else:
            # Fallback a ChatOllama local
            from langchain_ollama import ChatOllama
            from langchain_core.prompts import ChatPromptTemplate

            print("🤖 Corrección de transcripción usando ChatOllama local (Llama3)")
            llm = ChatOllama(model="llama3", temperature=0)
            prompt = ChatPromptTemplate.from_messages([
                ("system",
                 "Eres un corrector de transcripciones automaticas en espanol.\n"
                 "El texto fue generado por reconocimiento de voz (Whisper) y puede contener "
                 "palabras que suenan parecido a la original pero no tienen sentido en contexto.\n\n"
                 "REGLAS ESTRICTAS:\n"
                 "- Corrige UNICAMENTE palabras que claramente no tienen sentido en su contexto "
                 "y que son probablemente un error fonetico del transcriptor.\n"
                 "- NO cambies el significado, NO parafrasees, NO resumas, NO elimines contenido.\n"
                 "- NO corrijas afirmaciones aunque sean cientificamente incorrectas: eso no es tu trabajo.\n"
                 "- Devuelve el texto completo corregido, sin explicaciones ni comentarios previos.\n\n"
                 "EJEMPLO:\n"
                 "  Entrada:  'el bubo hervido es la mejor opcion para perder grasa'\n"
                 "  Salida:   'el huevo hervido es la mejor opcion para perder grasa'"),
                ("user", "{transcripcion}"),
            ])

            result = (prompt | llm).invoke({"transcripcion": texto})
            corregido = result.content.strip()

        # Safety: if the output diverges too much from the input, discard and keep original
        ratio = abs(len(corregido) - len(texto)) / max(len(texto), 1)
        if ratio > 0.4:
            print("  ⚠️ Corrección descartada (cambio excesivo en longitud)")
            return texto

        print("  ✅ Corrección de transcripción aplicada")
        return corregido
    except Exception as e:
        print(f"  ⚠️ Corrección de transcripción: {e}")
        return texto


def _transcribir_con_whisper(audio_path: str, connector = None) -> str | None:
    """Carga Whisper y transcribe el archivo en audio_path. Borra el archivo al terminar."""
    try:
        print("🎙️ Whisper está procesando el audio (esto puede tardar)...")
        model = _obtener_modelo_whisper()
        result = model.transcribe(audio_path, language="es")
        texto_raw = result["text"].strip()
        return _corregir_transcripcion(texto_raw, connector)
    except Exception as e:
        print(f"❌ Error en la transcripción: {e}")
        return None
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)


def transcribir_video(url: str, connector = None) -> str | None:
    """Descarga el audio de una URL (YouTube, Instagram, TikTok, etc.) y lo convierte a texto con Whisper."""
    os.makedirs("data/temp", exist_ok=True)
    unique_id = uuid.uuid4().hex[:8]
    audio_template = f"data/temp/audio_temp_{unique_id}"

    print(f"📥 Descargando audio de: {url}")
    # Primero intentamos con postprocesador FFmpeg para forzar conversión limpia a m4a
    ydl_opts = {
        "format": "bestaudio/best",
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "m4a",
            "preferredquality": "192",
        }],
        "outtmpl": f"{audio_template}.%(ext)s",
        "quiet": True,
        "no_warnings": True,
    }
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
    except Exception as e:
        print(f"⚠️ Error en descarga FFmpeg: {e}. Intentando descarga simple de m4a...")
        ydl_opts_simple = {
            "format": "m4a/bestaudio/best",
            "outtmpl": f"{audio_template}.%(ext)s",
            "quiet": True,
            "no_warnings": True,
        }
        try:
            with yt_dlp.YoutubeDL(ydl_opts_simple) as ydl:
                ydl.download([url])
        except Exception as e2:
            print(f"❌ Error crítico al descargar el vídeo: {e2}")
            return None

    # Descubrir qué archivo real ha descargado yt-dlp en data/temp
    posibles_archivos = glob.glob(f"{audio_template}.*")
    # Filtrar archivos temporales o de descarga incompleta
    posibles_archivos = [f for f in posibles_archivos if not f.endswith(".part") and not f.endswith(".temp")]

    if posibles_archivos:
        audio_path = posibles_archivos[0]
        print(f"✅ Audio descargado correctamente: {audio_path}")
    else:
        audio_path = f"{audio_template}.m4a"
        if not os.path.exists(audio_path):
            print(f"❌ No se encontró ningún archivo de audio descargado para {audio_template}")
            return None

    return _transcribir_con_whisper(audio_path, connector)


def transcribir_archivo(uploaded_file, connector = None) -> str | None:
    """Transcribe un archivo local subido desde Streamlit (UploadedFile o ruta str)."""
    os.makedirs("data/temp", exist_ok=True)

    if isinstance(uploaded_file, str):
        # Ruta directa al archivo en disco
        return _transcribir_con_whisper(uploaded_file, connector)

    # Objeto UploadedFile de Streamlit, usamos UUID para evitar colisiones
    unique_id = uuid.uuid4().hex[:8]
    name = getattr(uploaded_file, "name", "upload.mp4")
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else "mp4"
    temp_path = f"data/temp/upload_temp_{unique_id}.{ext}"

    try:
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.read())
        return _transcribir_con_whisper(temp_path, connector)
    except Exception as e:
        print(f"❌ Error al guardar el archivo subido: {e}")
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return None
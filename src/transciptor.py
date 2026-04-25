import yt_dlp
import whisper
import os

def transcribir_video(url_youtube):
    """Descarga el audio de YT y lo convierte a texto con Whisper"""
    # Creamos la carpeta data/temp si no existe
    os.makedirs("data/temp", exist_ok=True)
    audio_path = "data/temp/audio_temp.m4a"

    print(f"📥 Descargando audio de: {url_youtube}")
    
    ydl_opts = {
        'format': 'm4a/bestaudio/best',
        'outtmpl': 'data/temp/audio_temp.%(ext)s', # Nombre temporal
        'quiet': True,
        'no_warnings': True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url_youtube])
        
        print("🎙️ Whisper está procesando el audio (esto puede tardar)...")
        # Cargamos el modelo 'base' (equilibrio velocidad/precisión)
        model = whisper.load_model("base")
        
        # Transcribimos (especificamos español para ayudar al modelo)
        result = model.transcribe(audio_path, language="es")
        texto = result["text"].strip()
        
        # Limpieza: Borramos el audio para no llenar el disco
        if os.path.exists(audio_path):
            os.remove(audio_path)
            
        return texto

    except Exception as e:
        print(f"❌ Error en la transcripción: {e}")
        return None
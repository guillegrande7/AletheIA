import os
from dotenv import load_dotenv
from src.extractor import extraer_afirmaciones
from src.transciptor import transcribir_video
from src.checker import FactChecker
from datetime import datetime
import json

# Cargamos las variables de entorno
load_dotenv()

def guardar_informe_markdown(texto_original, resultados):
    """Genera un archivo .md profesional en data/processed/"""
    os.makedirs("data/processed", exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = f"data/processed/reporte_{timestamp}.md"
    
    # Usamos 'archivo' en lugar de 'f' para evitar conflictos
    with open(filepath, "w", encoding="utf-8") as archivo:
        archivo.write("# 🛡️ Informe de Fact-Checking\n\n")
        archivo.write(f"**Fecha del análisis:** {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\n\n")
        archivo.write("## 📝 Texto Original\n")
        archivo.write(f"> {texto_original}\n\n")
        archivo.write("---\n\n")
        archivo.write("## 🔍 Resultados del Análisis\n\n")
        
        for i, res in enumerate(resultados, 1):
            archivo.write(f"### {i}. Afirmación: {res['claim']}\n")
            archivo.write(f"- **Categoría:** {res['category']}\n")
            archivo.write(f"- **Veredicto:**\n\n{res['veredicto']}\n\n")
            
            if res.get('fuentes'):
                archivo.write("- **Fuentes originales:**\n")
                # Aquí usamos 'fuente' para el bucle, así no choca con 'archivo'
                for fuente in res['fuentes']:
                    archivo.write(f"  - [{fuente['fuente']}]({fuente['url']})\n")
            
            archivo.write("\n---\n")
            
    return filepath

def ejecutar_pipeline(input_usuario):
    print("\n" + "="*60)
    print("🚀 SISTEMA DE VERIFICACIÓN DE HECHOS (OLLAMA + GOOGLE)")
    print("="*60)
    
    # PASO 0: ¿Es un link de YouTube o es texto?
    if input_usuario.startswith("http"):
        print("🔗 Detectada URL de YouTube. Iniciando descarga...")
        texto_para_analizar = transcribir_video(input_usuario)
        if not texto_para_analizar:
            return
    else:
        texto_para_analizar = input_usuario

    # 1. Extracción de Claims
    print("\n📦 PASO 1: Extrayendo hechos verificables...")
    try:
        claims_data = extraer_afirmaciones(texto_para_analizar)
    except Exception as e:
        print(f"❌ Error crítico en el Extractor: {e}")
        return

    if not claims_data:
        print("⚠️ No se han identificado afirmaciones concretas.")
        return

    print(f"✅ Se han detectado {len(claims_data)} afirmaciones.")
    
    # 2. Inicializar el Verificador
    checker = FactChecker()
    resultados_finales = []
    
    # 3. Ciclo de Verificación
    print("\n🔍 PASO 2: Consultando fuentes y contrastando información...")
    for c in claims_data:
        evidencias = checker.buscar_en_google(c['text'])
        
        # Ahora resultado es un diccionario {"analisis": "...", "urls": [...]}
        resultado = checker.contrastar_veredicto(c['text'], evidencias)
        
        resultados_finales.append({
            "claim": c['text'],
            "category": c['category'],
            "reason": c['why_verifiable'],
            "veredicto": resultado["analisis"],
            "fuentes": resultado["urls"]
        })
    
    # 4. Generación de Salidas
    path_reporte = guardar_informe_markdown(texto_para_analizar, resultados_finales)
    
    print("\n" + "="*60)
    print(f"✨ ANÁLISIS FINALIZADO")
    print(f"📂 Informe guardado en: {path_reporte}")
    print("="*60)

if __name__ == "__main__":
    # Prueba con un discurso que mezcle temas variados
    discurso_test = """
    La inflación en España ha llegado al 12% este mes según los datos oficiales.""" 
    '''Además, el consumo de azúcar causa el 90% de los casos de hiperactividad.
    Por otro lado, se dice que el sol gira alrededor de la tierra.
    """'''
    discurso_test = '"La capital de Francia es Madrid. El sol es de color verde."'
    url_test = "https://www.youtube.com/shorts/xqxfaAMfqQE"
    ejecutar_pipeline(url_test)
#!/usr/bin/env python3
"""
Evaluador Offline para AletheIA (TFM)
Utiliza Ragas para medir Context Precision, Context Recall y Faithfulness.
"""

import sys
import types
import os
import json
import asyncio
import argparse
import pandas as pd
from datetime import datetime

# 1. Mock de langchain_community.chat_models.vertexai para evitar fallos de importación en Ragas
try:
    import langchain_community.chat_models.vertexai
except ModuleNotFoundError:
    dummy_module = types.ModuleType("langchain_community.chat_models.vertexai")
    dummy_module.ChatVertexAI = None
    sys.modules["langchain_community.chat_models.vertexai"] = dummy_module

# 2. Agregar directorio raíz al PATH para poder importar los módulos de src
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

# Importar componentes de AletheIA
from src.checker import FactChecker
from src.llm_connectors.ollama_connector import OllamaConnector
from src.llm_connectors.openai_connector import OpenAIConnector
from src.llm_connectors.gemini_connector import GeminiConnector

# Importar Ragas
from datasets import Dataset
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import faithfulness, context_precision, context_recall

def obtener_conector(nombre_modelo):
    if nombre_modelo == "Llama 3 (Local)":
        return OllamaConnector(model_name="llama3", temperature=0.0)
    elif nombre_modelo == "Llama 3.3 70B (Groq)":
        groq_key = os.getenv("GROQ_API_KEY", "")
        return OpenAIConnector(
            model_name="llama-3.3-70b-versatile",
            temperature=0.0,
            base_url="https://api.groq.com/openai/v1",
            api_key=groq_key,
        )
    elif nombre_modelo == "Gemini 2.5 Flash (Google)":
        return GeminiConnector(model_name="gemini-2.5-flash", temperature=0.0)
    else:
        raise ValueError(f"Modelo no soportado: {nombre_modelo}")

async def evaluar_claim(claim_item, checker):
    claim_text = claim_item["claim"]
    category = claim_item["category"]
    
    # Estructura que espera el FactChecker
    claim_dict = {
        "text": claim_text,
        "category": category,
        "why_verifiable": "Evaluación offline Ragas",
        "search_context": ""
    }
    
    print(f"\n🔍 [PROCESANDO] Claim #{claim_item['id']}: \"{claim_text}\" ({category})")
    
    try:
        # 1. Recuperación de evidencias
        start_time = datetime.now()
        evidencias = await checker.buscar_en_google(claim_dict)
        retrieval_time = (datetime.now() - start_time).total_seconds()
        
        # 2. Síntesis y Veredicto
        start_time = datetime.now()
        resultado = await checker.contrastar_veredicto(claim_dict, evidencias)
        synthesis_time = (datetime.now() - start_time).total_seconds()
        
        print(f"   ⏱️ Recuperación: {retrieval_time:.2f}s | Síntesis: {synthesis_time:.2f}s")
        
        # Extraer chunks de texto recuperado para Ragas (como lista de strings)
        contexts = [chunk.get("text", "") for chunk in evidencias.get("web_results", [])]
        
        # Si no se recuperó nada
        if not contexts:
            contexts = ["No se recuperó contexto de las fuentes."]
            
        return {
            "id": claim_item["id"],
            "question": claim_text,
            "category": category,
            "answer": resultado.get("analisis", ""),
            "contexts": contexts,
            "ground_truth": claim_item["explanation"],
            "veredicto_obtenido": resultado.get("analisis", "").split("\n")[0],
            "veredicto_esperado": claim_item["ground_truth"],
            "fuentes_encontradas": [f.get("url") for f in resultado.get("urls", []) if f.get("url")]
        }
    except Exception as e:
        print(f"   ❌ Error al evaluar claim #{claim_item['id']}: {e}")
        return None

async def main():
    parser = argparse.ArgumentParser(description="AletheIA RAG Evaluation Suite")
    parser.add_argument("--model", type=str, default="Gemini 2.5 Flash (Google)",
                        choices=["Llama 3 (Local)", "Llama 3.3 70B (Groq)", "Gemini 2.5 Flash (Google)"],
                        help="Modelo LLM a utilizar para el pipeline FactChecker")
    parser.add_argument("--limit", type=int, default=0, 
                        help="Límite máximo de afirmaciones a evaluar (0 para todas)")
    parser.add_argument("--dataset", type=str, default="golden_dataset.json",
                        help="Nombre del archivo JSON del dataset en el directorio de pruebas")
    parser.add_argument("--skip-ragas", action="store_true",
                        help="Omitir la evaluación de métricas Ragas (Faithfulness, etc.) y calcular solo la clasificación")
    args = parser.parse_args()

    # Cargar Dataset de Golden Truths
    dataset_path = os.path.join(os.path.dirname(__file__), args.dataset)
    if not os.path.exists(dataset_path):
        print(f"❌ Error: No se encontró el dataset en {dataset_path}")
        sys.exit(1)
        
    with open(dataset_path, "r", encoding="utf-8") as f:
        golden_claims = json.load(f)
        
    if args.limit > 0:
        golden_claims = golden_claims[:args.limit]
        print(f"📋 Evaluando un subconjunto de {len(golden_claims)} afirmaciones...")
    else:
        print(f"📋 Evaluando las {len(golden_claims)} afirmaciones del Golden Dataset...")

    # Inicializar conector y FactChecker de AletheIA
    print(f"⚙️ Inicializando FactChecker con modelo: {args.model}...")
    try:
        connector = obtener_conector(args.model)
        checker = FactChecker(connector=connector)
    except Exception as e:
        print(f"❌ Error al inicializar el conector o FactChecker: {e}")
        sys.exit(1)

    # Procesar claims en paralelo asíncrono
    tasks = [evaluar_claim(item, checker) for item in golden_claims]
    results = await asyncio.gather(*tasks)
    
    # Filtrar fallos
    eval_data = [r for r in results if r is not None]
    
    if not eval_data:
        print("❌ Error: No se pudieron procesar afirmaciones con éxito. Abortando evaluación.")
        sys.exit(1)

    print(f"\n✅ Pipeline finalizado. Procesados con éxito: {len(eval_data)} de {len(golden_claims)}")

    # Inicializar métricas por defecto
    scores_dict = {"faithfulness": 0.0, "context_precision": 0.0, "context_recall": 0.0}
    df_result = pd.DataFrame(index=range(len(eval_data)), columns=["faithfulness", "context_precision", "context_recall"]).fillna(0.0)

    if not args.skip_ragas:
        print("📊 Ejecutando evaluación con Ragas...")
        try:
            ragas_data = {
                "question": [item["question"] for item in eval_data],
                "contexts": [item["contexts"] for item in eval_data],
                "answer": [item["answer"] for item in eval_data],
                "ground_truth": [item["ground_truth"] for item in eval_data]
            }
            dataset = Dataset.from_dict(ragas_data)
            result = evaluate(
                dataset,
                metrics=[faithfulness, context_precision, context_recall]
            )
            scores_dict = result
            df_result = result.to_pandas()
            print("✅ Evaluación con Ragas completada con éxito.")
        except Exception as re:
            print(f"⚠️ Ragas falló o no está configurado ({re}). Se omiten métricas Ragas, pero se continúa con la clasificación.")

    try:
        # Guardar informe en un JSON detallado
        output_results = {
            "fecha_evaluacion": datetime.now().isoformat(),
            "modelo_pipeline": args.model,
            "metricas_globales": {k: float(v) for k, v in scores_dict.items()},
            "metricas_por_categoria": {},
            "detalles_por_claim": []
        }

        category_map = {item["id"]: item.get("category", "General") for item in golden_claims}

        for i, item in enumerate(eval_data):
            claim_detail = {
                "id": item["id"],
                "claim": item["question"],
                "category": category_map.get(item["id"], "General"),
                "veredicto_esperado": item["veredicto_esperado"],
                "veredicto_obtenido": item["veredicto_obtenido"],
                "coincide_veredicto": item["veredicto_esperado"] in item["veredicto_obtenido"],
                "fuentes_convalidadas": item["fuentes_encontradas"],
                "scores_ragas": {
                    "faithfulness": float(df_result.iloc[i]["faithfulness"]) if "faithfulness" in df_result.columns else 0.0,
                    "context_precision": float(df_result.iloc[i]["context_precision"]) if "context_precision" in df_result.columns else 0.0,
                    "context_recall": float(df_result.iloc[i]["context_recall"]) if "context_recall" in df_result.columns else 0.0
                }
            }
            output_results["detalles_por_claim"].append(claim_detail)

        # -----------------------------------------------------------------------
        # Métricas de clasificación: F1, Precision, Recall por clase de veredicto
        # -----------------------------------------------------------------------
        _agregar_metricas_clasificacion(output_results)
        _imprimir_metricas_clasificacion(output_results.get("metricas_clasificacion", {}))

        # -----------------------------------------------------------------------
        # Métricas por categoría: accuracy de veredicto + promedios Ragas
        # -----------------------------------------------------------------------
        _agregar_metricas_por_categoria(output_results)
        _imprimir_metricas_por_categoria(output_results["metricas_por_categoria"])

        output_file = os.path.join(os.path.dirname(__file__), "resultados_evaluacion.json")
        with open(output_file, "w", encoding="utf-8") as out_f:
            json.dump(output_results, out_f, indent=2, ensure_ascii=False)

        print(f"💾 Informe detallado de evaluación guardado en: {output_file}")
        
    except Exception as e:
        print(f"❌ Error durante la evaluación de Ragas: {e}")
        # Guardamos los resultados crudos del pipeline por si acaso
        output_raw = os.path.join(os.path.dirname(__file__), "resultados_pipeline_crudos.json")
        with open(output_raw, "w", encoding="utf-8") as out_raw:
            json.dump(eval_data, out_raw, indent=2, ensure_ascii=False)
        print(f"💾 Resultados del pipeline crudo guardados en: {output_raw}")

def _extraer_veredicto_limpio(texto: str) -> str:
    """Extrae el veredicto normalizado de una cadena formateada como '**Veredicto:** CIERTO ...'"""
    import re
    if not texto:
        return "INDETERMINADO"
    # Buscar patrón explícito del formato de salida
    m = re.search(r'\*{0,2}Veredicto:\*{0,2}\s*([A-ZÁÉÍÓÚÑ]+)', texto, re.IGNORECASE)
    if m:
        v = m.group(1).strip().upper()
        # Normalizar sinónimos
        if v in ("VERIFICADO", "VERDADERO", "CORRECTO", "TRUE"):
            return "CIERTO"
        return v
    # Fallback: primera palabra en mayúsculas que sea un veredicto conocido
    for token in texto.upper().split():
        token = re.sub(r'[^A-ZÁÉÍÓÚÑ]', '', token)
        if token in ("CIERTO", "FALSO", "ENGAÑOSO", "INDETERMINADO", "VERIFICADO"):
            return "CIERTO" if token == "VERIFICADO" else token
    return "INDETERMINADO"


def _normalizar_ground_truth(gt: str) -> str:
    """Convierte etiquetas del dataset a los 4 veredictos del sistema."""
    gt = (gt or "").strip().upper()
    if gt in ("VERIFICADO", "VERDADERO", "CORRECTO", "TRUE", "CIERTO"):
        return "CIERTO"
    return gt


def _agregar_metricas_clasificacion(output_results: dict) -> None:
    """
    Calcula precisión, recall y F1 por clase de veredicto (CIERTO/FALSO/ENGAÑOSO/INDETERMINADO)
    usando sklearn. Añade también accuracy global y macro-F1.
    """
    try:
        from sklearn.metrics import classification_report, accuracy_score
    except ImportError:
        print("⚠️ sklearn no instalado — omitiendo métricas F1. Instalar con: pip install scikit-learn")
        output_results["metricas_clasificacion"] = {"error": "sklearn no disponible"}
        return

    items = output_results.get("detalles_por_claim", [])
    if not items:
        return

    y_true = [_normalizar_ground_truth(it["veredicto_esperado"]) for it in items]
    y_pred = [_extraer_veredicto_limpio(it["veredicto_obtenido"]) for it in items]

    labels = sorted(set(y_true + y_pred))
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)

    # Guardar en formato limpio
    metricas = {
        "accuracy_global": round(accuracy, 4),
        "macro_f1": round(report.get("macro avg", {}).get("f1-score", 0.0), 4),
        "weighted_f1": round(report.get("weighted avg", {}).get("f1-score", 0.0), 4),
        "por_clase": {},
    }
    for label in labels:
        if label in report:
            metricas["por_clase"][label] = {
                "precision": round(report[label]["precision"], 4),
                "recall":    round(report[label]["recall"], 4),
                "f1":        round(report[label]["f1-score"], 4),
                "support":   int(report[label]["support"]),
            }

    output_results["metricas_clasificacion"] = metricas

    # Actualizar coincide_veredicto con la extracción robusta
    for it in items:
        it["veredicto_predicho_norm"] = _extraer_veredicto_limpio(it["veredicto_obtenido"])
        it["ground_truth_norm"] = _normalizar_ground_truth(it["veredicto_esperado"])
        it["coincide_veredicto"] = it["veredicto_predicho_norm"] == it["ground_truth_norm"]


def _imprimir_metricas_clasificacion(metricas: dict) -> None:
    if not metricas or "error" in metricas:
        return
    print("\n📊 ========================================================")
    print("📊 MÉTRICAS DE CLASIFICACIÓN DE VEREDICTOS")
    print("============================================================")
    print(f"  Accuracy global   : {metricas['accuracy_global']:.2%}")
    print(f"  Macro F1          : {metricas['macro_f1']:.4f}")
    print(f"  Weighted F1       : {metricas['weighted_f1']:.4f}")
    print(f"\n  {'Clase':<18} {'Precision':>10} {'Recall':>10} {'F1':>10} {'N':>6}")
    print(f"  {'-'*56}")
    for clase, scores in metricas.get("por_clase", {}).items():
        print(f"  {clase:<18} {scores['precision']:>10.4f} {scores['recall']:>10.4f} {scores['f1']:>10.4f} {scores['support']:>6}")
    print("============================================================\n")


def _agregar_metricas_por_categoria(output_results: dict) -> None:
    """
    Agrupa los detalles por claim según su categoría y calcula:
      - accuracy del veredicto (coincide_veredicto)
      - promedios de faithfulness, context_precision, context_recall
      - matriz de confusión simplificada (veredicto_esperado → veredicto_obtenido)
    """
    from collections import defaultdict

    grupos: dict[str, list[dict]] = defaultdict(list)
    for item in output_results["detalles_por_claim"]:
        cat = item.get("category", "General")
        grupos[cat].append(item)

    metricas: dict[str, dict] = {}
    for cat, items in sorted(grupos.items()):
        n = len(items)
        correctos = sum(1 for it in items if it["coincide_veredicto"])

        # Promedios Ragas (ignorar 0.0 de claims sin scores)
        def _avg(metric: str) -> float:
            vals = [it["scores_ragas"].get(metric, 0.0) for it in items]
            return round(sum(vals) / len(vals), 4) if vals else 0.0

        # Distribución de coincidencias por veredicto esperado (usando extracción robusta)
        confusion: dict[str, dict] = defaultdict(lambda: defaultdict(int))
        for it in items:
            esperado = _normalizar_ground_truth(it["veredicto_esperado"])
            obtenido = it.get("veredicto_predicho_norm") or _extraer_veredicto_limpio(it["veredicto_obtenido"])
            confusion[esperado][obtenido] += 1

        metricas[cat] = {
            "n_claims": n,
            "accuracy_veredicto": round(correctos / n, 4) if n else 0.0,
            "faithfulness_avg": _avg("faithfulness"),
            "context_precision_avg": _avg("context_precision"),
            "context_recall_avg": _avg("context_recall"),
            "confusion": {k: dict(v) for k, v in confusion.items()},
        }

    output_results["metricas_por_categoria"] = metricas


def _imprimir_metricas_por_categoria(metricas: dict) -> None:
    print("\n📊 ========================================================")
    print("📊 MÉTRICAS POR CATEGORÍA")
    print("============================================================")
    for cat, m in metricas.items():
        print(f"\n  📁 {cat.upper()} (n={m['n_claims']})")
        print(f"     Accuracy veredicto : {m['accuracy_veredicto']:.2%}")
        print(f"     Faithfulness (avg) : {m['faithfulness_avg']:.4f}")
        print(f"     Context Precision  : {m['context_precision_avg']:.4f}")
        print(f"     Context Recall     : {m['context_recall_avg']:.4f}")
        print(f"     Confusión (esperado → obtenido):")
        for esperado, obtenidos in m["confusion"].items():
            for obtenido, cnt in obtenidos.items():
                marca = "✅" if esperado in obtenido else "❌"
                print(f"       {marca}  {esperado:15s} → {obtenido} ({cnt}x)")
    print("============================================================\n")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except IndexError:
        # Controlar error de limpieza de loop en Python 3.13
        pass

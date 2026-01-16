from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import os
import numpy as np

# --- 1. CONFIGURAÇÃO DA API ---
app = FastAPI(
    title="Hooney Sentiment API",
    description="API B2B para análise de sentimento de filmes (PoC Letterboxd/TMDB).",
    version="1.0.0"
)

# --- 2. CARREGAMENTO DO MODELO (Na inicialização) ---
MODEL_PATH = "modelo_sentimento_v1.pkl"
model_pipeline = None

print("⚙️ Carregando Cérebro da IA...")
if os.path.exists(MODEL_PATH):
    try:
        model_pipeline = joblib.load(MODEL_PATH)
        print("✅ Modelo carregado com sucesso!")
    except Exception as e:
        print(f"❌ Erro ao ler o arquivo pickle: {e}")
else:
    print(f"⚠️ AVISO: '{MODEL_PATH}' não encontrado. A API vai rodar em modo 'Dummy' (Simulação) para teste.")

# --- 3. DEFINIÇÃO DOS DADOS (Pydantic) ---
# Isso garante que quem usar sua API mande os dados certos
class ReviewRequest(BaseModel):
    text: str
    source: str = "tmdb"  # Opcional, valor padrão

class ReviewResponse(BaseModel):
    sentiment: str
    confidence: float
    human_review_needed: bool
    processed_text: str

# --- 4. ENDPOINTS (As "Portas" da API) ---

@app.get("/")
def health_check():
    """Verifica se a API está viva."""
    return {"status": "online", "model_loaded": model_pipeline is not None}

@app.post("/predict", response_model=ReviewResponse)
def predict_sentiment(request: ReviewRequest):
    """
    Recebe uma review e retorna o sentimento.
    """
    input_text = request.text
    
    if not input_text:
        raise HTTPException(status_code=400, detail="O texto da review não pode estar vazio.")

    # Lógica de Inferência
    if model_pipeline:
        # O modelo real
        pred_label = model_pipeline.predict([input_text])[0]
        probs = model_pipeline.predict_proba([input_text])[0]
        confidence = max(probs)
    else:
        # Modo Dummy (caso você não tenha treinado o modelo ainda)
        import random
        pred_label = random.choice(["Positivo", "Negativo", "Neutro"])
        confidence = random.uniform(0.3, 0.9)

    # --- LIMPEZA DE DADOS (Sanitization) ---
    # Aqui convertemos os tipos numpy (np.float64) para tipos Python nativos
    # Isso resolve o problema visual do JSON que vimos antes.
    
    confidence_clean = float(confidence)  # Converte np.float64 -> float
    is_human_needed = bool(confidence_clean < 0.60) # Regra de negócio (< 60%)

    return {
        "sentiment": pred_label,
        "confidence": round(confidence_clean * 100, 2), # Porcentagem bonita
        "human_review_needed": is_human_needed,
        "processed_text": input_text[:50] + "..." if len(input_text) > 50 else input_text
    }

# Para rodar direto pelo botão "Play" da IDE (Opcional)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import os
import numpy as np

app = FastAPI(
    title="Hooney Sentiment API",
    description="API B2B para análise de sentimento de filmes (PoC Letterboxd/TMDB).",
    version="1.0.0"
)

MODEL_PATH = "modelo_sentimento_v1.pkl"
model_pipeline = None

print("⚙️ Carregando Modelo da IA...")
if os.path.exists(MODEL_PATH):
    try:
        model_pipeline = joblib.load(MODEL_PATH)
        print("✅ Modelo carregado com sucesso!")
    except Exception as e:
        print(f"❌ Erro ao ler o arquivo pickle: {e}")
else:
    print(f"⚠️ AVISO: '{MODEL_PATH}' não encontrado. A API vai rodar em modo 'dummy' (simulação) para teste.")

class ReviewRequest(BaseModel):
    text: str
    source: str = "tmdb"  

class ReviewResponse(BaseModel):
    sentiment: str
    confidence: float
    human_review_needed: bool
    processed_text: str


@app.get("/")
def health_check():
    """verifica se a API está viva."""
    return {"status": "online", "model_loaded": model_pipeline is not None}

@app.post("/predict", response_model=ReviewResponse)
def predict_sentiment(request: ReviewRequest):
    """
    recebe uma review e retorna o sentimento.
    """
    input_text = request.text
    
    if not input_text:
        raise HTTPException(status_code=400, detail="O texto da review não pode estar vazio.")

    if model_pipeline:
        pred_label = model_pipeline.predict([input_text])[0]
        probs = model_pipeline.predict_proba([input_text])[0]
        confidence = max(probs)
    else:
        # modo dummy (caso não tenha treinado o modelo ainda)
        import random
        pred_label = random.choice(["Positivo", "Negativo", "Neutro"])
        confidence = random.uniform(0.3, 0.9)

    # converter os tipos numpy (np.float64) para tipos python nativos
    # resolve o problema visual do json de antes
    
    confidence_clean = float(confidence)  
    is_human_needed = bool(confidence_clean < 0.60) # regra de negócio (< 60%)

    return {
        "sentiment": pred_label,
        "confidence": round(confidence_clean * 100, 2), 
        "human_review_needed": is_human_needed,
        "processed_text": input_text[:50] + "..." if len(input_text) > 50 else input_text
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Simulador Severidad Vial SUTRAN - Caso 7")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

pipe = joblib.load("model_sutran.joblib")


class EventoVial(BaseModel):
    DEPARTAMENTO: str
    CODIGO_VÍA: str
    MODALIDAD: str
    KM_NUM: float
    HORA_NUM: float
    MES: int
    modo_fallo: str | None = None  # None, "depto_30", "outlier", "desconocido"


@app.get("/")
def health():
    return {"status": "ok", "modelo": "RandomForestClassifier (max_depth=15)"}


@app.post("/predict")
def predict(evento: EventoVial):
    row = pd.DataFrame([evento.model_dump(exclude={"modo_fallo"})])

    if evento.modo_fallo == "depto_30":
        row["DEPARTAMENTO"] = "SIN_SENAL_RED"
    elif evento.modo_fallo == "outlier":
        row["KM_NUM"] = -9999.0
        row["HORA_NUM"] = 99.0
    elif evento.modo_fallo == "desconocido":
        row["MODALIDAD"] = "NO_REGISTRADA"

    pred = pipe.predict(row)[0]
    probs = dict(zip(pipe.classes_, [round(float(p), 4) for p in pipe.predict_proba(row)[0]]))
    alerta_calidad = (
        evento.modo_fallo is not None
        or not (0 <= evento.HORA_NUM <= 23)
        or evento.KM_NUM < 0
    )
    return {
        "severidad_predicha": pred,
        "probabilidades": probs,
        "alerta_calidad": alerta_calidad,
        "modo_fallo_aplicado": evento.modo_fallo,
    }


import json
import math
import os
from typing import Dict, Tuple, List, Optional
import numpy as np
import pandas as pd
import streamlit as st

# Optional: scikit-learn for linear regression forecast
try:
    from sklearn.linear_model import LinearRegression
    _SKLEARN_OK = True
except Exception:
    _SKLEARN_OK = False

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".mplconfig"))
try:
    import matplotlib
    matplotlib.use("Agg", force=True)
except Exception:
    pass

# ===== Default Config =====
DEFAULT_CONFIG = {
    "metas": {"mencoes": 500, "engajamentos": 6000, "sentimento": 70.0, "brandfit": 7.0},
    "pesos_iniciais": {"mencoes": 0.5, "engajamentos": 2.0, "sentimento": 1.0, "brandfit": 0.75},
    "caps": {"ratio_cap": 2.0},
    "logistic_k": 4.0,
}

# ===== Helper: avaliar expressões numéricas com segurança =====
import ast

ALLOWED_BINOP = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
ALLOWED_UNARY = (ast.UAdd, ast.USub)

def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Num):  # Python <3.8 compat
        return float(node.n)
    if hasattr(ast, "Constant") and isinstance(node, ast.Constant):  # Python 3.8+
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise ValueError("Apenas números são permitidos.")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ALLOWED_UNARY):
        return +_eval_node(node.operand) if isinstance(node.op, ast.UAdd) else -_eval_node(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ALLOWED_BINOP):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Add): return left + right
        if isinstance(node.op, ast.Sub): return left - right
        if isinstance(node.op, ast.Mult): return left * right
        if isinstance(node.op, ast.Div): return left / right
        if isinstance(node.op, ast.FloorDiv): return left // right
        if isinstance(node.op, ast.Mod): return left % right
        if isinstance(node.op, ast.Pow): return left ** right
    raise ValueError("Expressão inválida. Use apenas números e operadores: + - * / // % ** e parênteses.")

def eval_numeric_expr(expr: str, *, minimum: float = 0.0) -> float:
    expr = (expr or "").strip()
    if expr == "":
        return float(minimum)
    try:
        tree = ast.parse(expr, mode="eval")
        val = float(_eval_node(tree))
        if val < minimum:
            val = minimum
        return val
    except Exception as e:
        raise ValueError(f"Não foi possível avaliar a expressão: {e}")

# ===== Funções principais =====
def normalize_features(mencoes, engaj, sentimento, brandfit, CONFIG):
    metas = CONFIG["metas"]; caps = CONFIG["caps"]
    r_menc = min(max(0.0, mencoes / max(1.0, metas["mencoes"])), caps["ratio_cap"])
    r_eng  = min(max(0.0, engaj   / max(1.0, metas["engajamentos"])), caps["ratio_cap"])
    r_sent = min(max(0.0, sentimento / max(1e-6, metas["sentimento"])), caps["ratio_cap"])
    r_bfit = min(max(0.0, brandfit / max(1e-6, metas["brandfit"])), caps["ratio_cap"])
    menc_log = math.log1p(mencoes) / math.log1p(metas["mencoes"])
    eng_log  = math.log1p(engaj)   / math.log1p(metas["engajamentos"])
    sent_smooth = math.tanh(r_sent)
    bfit_smooth = math.tanh(r_bfit)
    return np.array([r_menc, menc_log, r_eng, eng_log, r_sent, sent_smooth, r_bfit, bfit_smooth], dtype=float)

def compute_composite(features, CONFIG):
    pesos = CONFIG["pesos_iniciais"]
    r_menc, menc_log, r_eng, eng_log, r_sent, sent_smooth, r_bfit, bfit_smooth = features
    comp_menc = 0.5*r_menc + 0.5*menc_log
    comp_eng  = 0.5*r_eng  + 0.5*eng_log
    comp_sent = 0.5*r_sent + 0.5*sent_smooth
    comp_bfit = 0.5*r_bfit + 0.5*bfit_smooth
    w = np.array([pesos["mencoes"], pesos["engajamentos"], pesos["sentimento"], pesos["brandfit"]], dtype=float)
    w = w / (w.sum() if w.sum() != 0 else 1.0)
    composite = w[0]*comp_menc + w[1]*comp_eng + w[2]*comp_sent + w[3]*comp_bfit
    comps = {"mencoes": comp_menc, "engajamentos": comp_eng, "sentimento": comp_sent, "brandfit": comp_bfit}
    weights = {"mencoes": w[0], "engajamentos": w[1], "sentimento": w[2], "brandfit": w[3]}
    return composite, comps, weights

def composite_to_score(composite, CONFIG):
    k = CONFIG["logistic_k"]
    prob_like = 1.0 / (1.0 + math.exp(-k*(composite - 1.0)))
    return float(100.0 * prob_like)

def classify(score):
    if score <= 40:  return "FRIA"
    if score <= 74:  return "MORNA"
    return "QUENTE"

# =========================
# Streamlit App
# =========================
def main():
    st.set_page_config(page_title="Temperatura da Pauta — Pro v5+Forecast", page_icon="🔥", layout="wide")
    st.title("🔥 Temperatura da Pauta — Pro v5 (+ Previsão 15 dias)")
    st.write("Bem-vindo ao app de análise e previsão!")

    st.sidebar.header("Configurações")
    meta_menc = st.sidebar.number_input("Meta de Menções", min_value=0, value=int(DEFAULT_CONFIG["metas"]["mencoes"]))
    meta_eng = st.sidebar.number_input("Meta de Engajamentos", min_value=0, value=int(DEFAULT_CONFIG["metas"]["engajamentos"]))

    menc = st.number_input("Menções", min_value=0, value=120)
    eng = st.number_input("Engajamentos", min_value=0, value=3000)
    sent = st.number_input("Sentimento (%)", min_value=0.0, max_value=100.0, value=72.0)
    brandfit = st.number_input("Brandfit (0-10)", min_value=0.0, max_value=10.0, value=7.5)

    CONFIG = DEFAULT_CONFIG.copy()
    CONFIG["metas"]["mencoes"] = meta_menc
    CONFIG["metas"]["engajamentos"] = meta_eng

    feats = normalize_features(menc, eng, sent, brandfit, CONFIG)
    composite, _, _ = compute_composite(feats, CONFIG)
    score = composite_to_score(composite, CONFIG)
    classe = classify(score)

    st.metric("Score Final", f"{score:.1f}")
    st.metric("Classificação", classe)

if __name__ == "__main__":
    main()

import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="GitHub Stars Predictor",
    page_icon="⭐",
    layout="centered"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');
    
    html, body, [class*="css"], .stMarkdown {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }
    
    .main-title {
        text-align: center;
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #6366f1, #a855f7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        text-align: center;
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    .result-container {
        margin-top: 2rem;
        padding: 1.5rem;
        border-radius: 12px;
        background-color: rgba(99, 102, 241, 0.05);
        border: 1px solid rgba(99, 102, 241, 0.15);
    }
    
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #6366f1, #a855f7) !important;
        color: white !important;
        border: none !important;
        padding: 0.75rem 2rem !important;
        font-size: 1.1rem !important;
        font-weight: 700 !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.2) !important;
        transition: all 0.3s ease !important;
        width: 100% !important;
    }
    
    div.stButton > button:first-child:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.4) !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">⭐ GitHub Stars Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Preveja o número de estrelas do seu repositório de forma simples e direta</div>', unsafe_allow_html=True)

@st.cache_resource
def load_model():
    model_path = os.path.join("assets", "model.pkl")
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

model = load_model()

if model is None:
    st.error("⚠️ O arquivo do modelo `model.pkl` não foi encontrado na pasta `assets`. Por favor, execute `train.py` primeiro para gerar o modelo.")
    st.stop()

st.markdown("### 📊 Insira os dados do repositório:")

commits = st.slider(
    "Quantidade de Commits:",
    min_value=0,
    max_value=10000,
    value=5000,
    step=100,
    help="Quantidade de commits realizados no repositório."
)

pull_requests = st.slider(
    "Quantidade de Pull Requests:",
    min_value=0,
    max_value=5000,
    value=1500,
    step=50,
    help="Quantidade total de pull requests abertos ou fechados."
)

forks = st.slider(
    "Quantidade de Forks:",
    min_value=0,
    max_value=5000,
    value=2000,
    step=50,
    help="Quantidade de bifurcações (forks) do projeto."
)

st.markdown("<br>", unsafe_allow_html=True)

if st.button("🔮 Gerar Previsão"):
    input_data = pd.DataFrame([[commits, pull_requests, forks]], columns=['commit_count', 'pull_requests', 'forks_count'])
    
    prediction = model.predict(input_data)[0]
    prediction = max(0, int(round(prediction)))  
    st.markdown('<div class="result-container">', unsafe_allow_html=True)
    st.metric(label="Estrelas Estimadas", value=f"{prediction:,} ⭐")
    
    if prediction < 500:
        st.info("💡 **Repositório Iniciante / Nicho**: Foco em promover o projeto para alcançar mais forks e commits!")
    elif prediction < 5000:
        st.success("🚀 **Repositório Popular**: Excelente engajamento! Seu projeto atrai interesse genuíno da comunidade.")
    else:
        st.success("👑 **Repositório de Alta Relevância**: Nível de destaque global com grande volume de interações.")
    st.markdown('</div>', unsafe_allow_html=True)

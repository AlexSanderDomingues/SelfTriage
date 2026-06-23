import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Triagem de Pacientes - SRAG", layout="centered")

st.title("🏥 Sistema de Triagem de Pacientes (SRAG)")
st.write("Insira os dados do paciente abaixo para calcular a gravidade do caso.")

# Carrega os modelos instantaneamente a partir dos ficheiros exportados
@st.cache_resource
def carregar_modelos_treinados():
    try:
        mod_com = joblib.load("modelo_com_sat.pkl")
        mod_sem = joblib.load("modelo_sem_sat.pkl")
        return mod_com, mod_sem
    except FileNotFoundError:
        st.error("Erro: Os ficheiros do modelo (.pkl) não foram encontrados no repositório.")
        st.stop()

modelo_com_sat, modelo_sem_sat = carregar_modelos_treinados()

# Definição manual das colunas que os modelos esperam
col_completo = ["NU_IDADE_N", "FEBRE", "TOSSE", "DISPNEIA", "DESC_RESP", "SATURACAO"]
col_sem_sat = ["NU_IDADE_N", "FEBRE", "TOSSE", "DISPNEIA", "DESC_RESP"]

# --- INTERFACE DO UTILIZADOR ---
col1, col2 = st.columns(2)

with col1:
    idade = st.number_input("Qual a idade do paciente?", min_value=0, max_value=120, value=30)
    febre = st.selectbox("Apresenta febre?", options=[1, 0], format_func=lambda x: "Sim" if x == 1 else "Não")
    tosse = st.selectbox("Apresenta tosse?", options=[1, 0], format_func=lambda x: "Sim" if x == 1 else "Não")

with col2:
    dispneia = st.selectbox("Apresenta falta de ar (dispneia)?", options=[1, 0], format_func=lambda x: "Sim" if x == 1 else "Não")
    desconforto = st.selectbox("Apresenta desconforto respiratório visível?", options=[1, 0], format_func=lambda x: "Sim" if x == 1 else "Não")
    tem_oximetro = st.radio("O paciente tem oxímetro para medir a saturação?", options=["Sim", "Não"])

sat_input = 0
if tem_oximetro == "Sim":
    sat_input = st.selectbox("A saturação está abaixo de 95% no aparelho?", options=[1, 0], format_func=lambda x: "Sim" if x == 1 else "Não")

st.markdown("---")

if st.button("⚡ Executar Classificação da Triagem", type="primary"):
    if tem_oximetro == "Sim":
        paciente = pd.DataFrame([[idade, febre, tosse, dispneia, desconforto, sat_input]], columns=col_completo)
        resultado = modelo_com_sat.predict(paciente)[0]
        probabilidades = modelo_com_sat.predict_proba(paciente)[0]
        classes = modelo_com_sat.classes_
    else:
        st.info("ℹ️ Processando triagem sem dados de saturação...")
        paciente = pd.DataFrame([[idade, febre, tosse, dispneia, desconforto]], columns=col_sem_sat)
        resultado = modelo_sem_sat.predict(paciente)[0]
        probabilidades = modelo_sem_sat.predict_proba(paciente)[0]
        classes = modelo_sem_sat.classes_

    # Exibição do Resultado estilizado
    cor_alerta = "🔴" if resultado == "Emergente" else "🟡" if resultado == "Urgente" else "🟢"
    st.subheader(f"Resultado: {cor_alerta} {resultado.upper()}")
    
    st.write("**Probabilidades calculadas pelo modelo:**")
    for c, proba in zip(classes, probabilidades):
        st.progress(float(proba), text=f"{c}: {proba * 100:.1f}%")
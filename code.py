import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Triagem de Pacientes - SRAG", layout="centered")

st.title("🏥 Sistema de Triagem de Pacientes (SRAG)")
st.write("Insira os dados do paciente abaixo para calcular a gravidade do caso.")

# Usamos o cache para carregar os dados e treinar o modelo apenas uma vez
@st.cache_resource
def inicializar_modelos():
    # Carregando os dados (certifique-se de que o arquivo 'dados.csv' esteja na mesma pasta)
    try:
        df_srag = pd.read_csv("dados.csv", sep=";", low_memory=False)
    except FileNotFoundError:
        st.error("Erro: O arquivo 'dados.csv' não foi encontrado. Certifique-se de enviá-lo junto com o código.")
        st.stop()

    colunas_necessarias = ["NU_IDADE_N", "FEBRE", "TOSSE", "DISPNEIA", "DESC_RESP", "SATURACAO", "CLASSI_FIN"]
    df_filtrado = df_srag[colunas_necessarias].dropna(subset=["CLASSI_FIN"])
    df_filtrado = df_filtrado.apply(pd.to_numeric, errors="coerce")
    df_filtrado = df_filtrado.dropna(subset=["CLASSI_FIN", "DISPNEIA", "TOSSE"])

    sintomas = ["FEBRE", "TOSSE", "DISPNEIA", "DESC_RESP", "SATURACAO"]
    for sintoma in sintomas:
        df_filtrado[sintoma] = df_filtrado[sintoma].apply(lambda x: 1 if x == 1 else 0)

    def definir_gravidade(linha):
        if linha["CLASSI_FIN"] == 5:
            return "Pouco Urgente"
        elif linha["CLASSI_FIN"] in [1, 2, 3] and linha["SATURACAO"] == 0:
            return "Urgente"
        else:
            return "Emergente"

    df_filtrado["gravidade"] = df_filtrado.apply(definir_gravidade, axis=1)

    X_completo = df_filtrado.drop(["CLASSI_FIN", "gravidade"], axis=1)
    X_sem_sat = df_filtrado.drop(["CLASSI_FIN", "gravidade", "SATURACAO"], axis=1)
    y = df_filtrado["gravidade"]

    # Modelo completo (Usa a Saturação)
    modelo_com_sat = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo_com_sat.fit(X_completo, y)

    # Modelo sem Saturação
    modelo_sem_sat = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo_sem_sat.fit(X_sem_sat, y)

    return modelo_com_sat, modelo_sem_sat, X_completo.columns, X_sem_sat.columns

# Inicializa o treino em segundo plano
modelo_com_sat, modelo_sem_sat, col_completo, col_sem_sat = inicializar_modelos()

# --- INTERFACE DO USUÁRIO ---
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
    
    # Exibir probabilidades
    st.write("**Probabilidades calculadas pelo modelo:**")
    for c, proba in zip(classes, probabilidades):
        st.progress(float(proba), text=f"{c}: {proba * 100:.1f}%")
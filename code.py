import streamlit as st
import pandas as pd
import joblib

# Configuração da página com um visual mais profissional
st.set_page_config(
    page_title="Triagem Inteligente - SRAG", 
    page_icon="🏥", 
    layout="centered"
)

st.title("🏥 Sistema de Triagem de Pacientes (SRAG)")
st.write("Insira os dados clínicos do paciente abaixo para calcular a gravidade do caso com suporte de Inteligência Artificial.")

# Carrega os modelos em cache para máxima performance
@st.cache_resource
def carregar_modelos_treinados():
    try:
        mod_com = joblib.load("modelo_com_sat.pkl")
        mod_sem = joblib.load("modelo_sem_sat.pkl")
        return mod_com, mod_sem
    except FileNotFoundError:
        st.error("❌ Erro grave: Os ficheiros do modelo (.pkl) não foram encontrados no repositório. Execute o script de treino primeiro.")
        st.stop()

modelo_com_sat, modelo_sem_sat = carregar_modelos_treinados()

# Definição manual das colunas esperadas pelos modelos
col_completo = ["NU_IDADE_N", "FEBRE", "TOSSE", "DISPNEIA", "DESC_RESP", "SATURACAO"]
col_sem_sat = ["NU_IDADE_N", "FEBRE", "TOSSE", "DISPNEIA", "DESC_RESP"]

# --- INTERFACE DO UTILIZADOR ---
st.subheader("📋 Dados Clínicos e Sintomas")
col1, col2 = st.columns(2)

with col1:
    idade = st.number_input("Qual a idade do paciente?", min_value=0, max_value=120, value=30, step=1)
    febre = st.selectbox("Apresenta febre?", options=[1, 0], format_func=lambda x: "Sim" if x == 1 else "Não", index=1)
    tosse = st.selectbox("Apresenta tosse?", options=[1, 0], format_func=lambda x: "Sim" if x == 1 else "Não", index=1)

with col2:
    dispneia = st.selectbox("Apresenta falta de ar (dispneia)?", options=[1, 0], format_func=lambda x: "Sim" if x == 1 else "Não", index=1)
    desconforto = st.selectbox("Apresenta desconforto respiratório visível?", options=[1, 0], format_func=lambda x: "Sim" if x == 1 else "Não", index=1)
    tem_oximetro = st.radio("O paciente tem oxímetro para medir a saturação?", options=["Sim", "Não"], index=1)

# Lógica condicional para o oxímetro
sat_input = 0
if tem_oximetro == "Sim":
    st.markdown("---")
    sat_input = st.selectbox("⚠️ A saturação está abaixo de 95% no aparelho?", options=[1, 0], format_func=lambda x: "Sim (Abaixo de 95%)" if x == 1 else "Não (95% ou mais)", index=1)

st.markdown("---")

# --- PROCESSAMENTO DA TRIAGEM ---
if st.button("⚡ Executar Classificação da Triagem", type="primary", use_container_width=True):
    
    # 🛡️ TRAVA DE SEGURANÇA CLÍNICA (Evita alucinação matemática do modelo)
    # Se o paciente marcar "Não" para absolutamente todos os sintomas:
    if febre == 0 and tosse == 0 and dispneia == 0 and desconforto == 0 and sat_input == 0:
        resultado = "Pouco Urgente"
        classes = ["Pouco Urgente", "Urgente", "Emergente"]
        probabilidades = [1.0, 0.0, 0.0]  # Certeza clínica absoluta
        st.success("✅ Triagem concluída via Regra de Segurança Clínica.")
    else:
        # Se houver sintomas, a Inteligência Artificial entra em ação
        if tem_oximetro == "Sim":
            paciente = pd.DataFrame([[idade, febre, tosse, dispneia, desconforto, sat_input]], columns=col_completo)
            resultado = modelo_com_sat.predict(paciente)[0]
            probabilidades = modelo_com_sat.predict_proba(paciente)[0]
            classes = modelo_com_sat.classes_
        else:
            st.info("ℹ️ Processando dados com o modelo preditivo sem dados de saturação...")
            paciente = pd.DataFrame([[idade, febre, tosse, dispneia, desconforto]], columns=col_sem_sat)
            resultado = modelo_sem_sat.predict(paciente)[0]
            probabilidades = modelo_sem_sat.predict_proba(paciente)[0]
            classes = modelo_sem_sat.classes_

    # --- EXIBIÇÃO VISUAL TURBINADA DOS RESULTADOS ---
    st.subheader("📊 Resultado da Classificação")
    
    # Customização visual baseada no nível de gravidade
    if resultado == "Emergente":
        st.error("🚨 CLASSIFICAÇÃO: EMERGENTE (Risco Iminente de Morte)")
        st.markdown("> **Conduta recomendada:** Encaminhamento imediato para a sala vermelha / estabilização respiratória e suporte de oxigênio.")
    elif resultado == "Urgente":
        st.warning("🟡 CLASSIFICAÇÃO: URGENTE (Caso Grave)")
        st.markdown("> **Conduta recomendada:** Atendimento médico rápido prioritário. Necessita de avaliação antes de possíveis complicações.")
    else:
        st.success("🟢 CLASSIFICAÇÃO: POUCO URGENTE (Caso Leve)")
        st.markdown("> **Conduta recomendada:** Atendimento conforme fila padrão ou direcionamento para unidade básica/cuidados ambulatoriais.")

    st.markdown("#### 📈 Certeza Estatística do Modelo")
    
    # Mapeia as probabilidades para exibição organizada
    dict_prob = dict(zip(classes, probabilidades))
    ordem_exibicao = ["Pouco Urgente", "Urgente", "Emergente"]
    
    for c in ordem_exibicao:
        if c in dict_prob:
            proba = dict_prob[c]
            st.write(f"**{c}:** {proba * 100:.1f}%")
            st.progress(float(proba))
# ============================================================
# APLICACIÓN STREAMLIT - MODELO RIDGE ANCHOVETA
# ============================================================

import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# ============================================================
# CONFIGURACIÓN DE LA PÁGINA
# ============================================================
st.set_page_config(
    page_title="Predicción de Descarga | Anchoveta",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# ESTILOS CSS PERSONALIZADOS (TEMA MARÍTIMO / EJECUTIVO)
# ============================================================
st.markdown("""
<style>
    /* Fondo principal suave y tipografía limpia */
    .stApp {
        background-color: #F4F7FA;
    }

    /* Encabezado principal estilo Banner */
    .main-header {
        background: linear-gradient(135deg, #0A2540 0%, #1B4965 100%);
        padding: 2rem 2.5rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 20px rgba(10, 37, 64, 0.15);
    }
    .main-header h1 {
        color: #FFFFFF;
        font-size: 2.1rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        color: #BEE9E8;
        font-size: 1.05rem;
        margin: 0;
    }

    /* Tarjetas de KPI */
    .kpi-card {
        background-color: #FFFFFF;
        border-radius: 12px;
        padding: 1.4rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        border-left: 5px solid #1B4965;
        text-align: center;
    }
    .kpi-card.highlight {
        border-left: 5px solid #00A896;
        background: linear-gradient(180deg, #FFFFFF 0%, #F0FDFB 100%);
    }
    .kpi-title {
        color: #5C6F82;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.4rem;
    }
    .kpi-value {
        color: #0A2540;
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
    }
    .kpi-value.accent {
        color: #008073;
    }
    .kpi-sub {
        color: #7A8B9C;
        font-size: 0.82rem;
        margin-top: 0.25rem;
    }

    /* Botón principal en Sidebar */
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #00A896 0%, #028090 100%);
        color: white;
        font-weight: 600;
        border: none;
        border-radius: 8px;
        padding: 0.65rem 1.2rem;
        width: 100%;
        font-size: 1rem;
        transition: all 0.2s ease-in-out;
        box-shadow: 0 4px 10px rgba(0, 168, 150, 0.3);
    }
    div.stButton > button:first-child:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 14px rgba(0, 168, 150, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# CARGAR MODELO (CON CACHÉ PARA MAYOR VELOCIDAD)
# ============================================================
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_ridge_anchoveta.joblib")

try:
    modelo = cargar_modelo()
except Exception as e:
    st.error("No se pudo cargar el archivo 'modelo_ridge_anchoveta.joblib'. Verifica que esté en el repositorio.")
    st.stop()

# ============================================================
# ENCABEZADO PRINCIPAL
# ============================================================
st.markdown("""
<div class="main-header">
    <h1>🐟 Sistema Predictivo de Descarga de Anchoveta</h1>
    <p>Estimación de Toneladas Métricas Descargadas (TMDESCARGADA) mediante Regresión Ridge</p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# BARRA LATERAL (PARÁMETROS DE ENTRADA)
# ============================================================
with st.sidebar:
    st.markdown("## ⚙️ Parámetros de Embarcación")
    st.caption("Configure los datos operativos para ejecutar la estimación.")
    st.markdown("---")

    # 1. Toneladas Declaradas
    tmdeclarada = st.number_input(
        "📦 Toneladas Declaradas (TM)",
        min_value=0.0,
        value=150.0,
        step=5.0,
        format="%.2f",
        help="Volumen de captura declarado previamente."
    )

    # 2. Mes de Descarga (Selector visual con nombre del mes, devuelve el número 1-12)
    meses_dict = {
        1: "01 - Enero", 2: "02 - Febrero", 3: "03 - Marzo",
        4: "04 - Abril", 5: "05 - Mayo", 6: "06 - Junio",
        7: "07 - Julio", 8: "08 - Agosto", 9: "09 - Septiembre",
        10: "10 - Octubre", 11: "11 - Noviembre", 12: "12 - Diciembre"
    }
    mes_descarga = st.selectbox(
        "📅 Mes de Descarga",
        options=list(meses_dict.keys()),
        format_func=lambda x: meses_dict[x],
        index=4  # Mayo por defecto
    )

    # 3. Zona Pesquera (Opciones exactas)
    zona = st.selectbox(
        "📍 Zona de Pesca",
        options=["Norte-Centro", "Sur"],
        index=0,
        help="Región del litoral peruano donde se realiza la descarga."
    )

    # 4. Tipo de Casco (Opciones exactas)
    casco = st.selectbox(
        "🚢 Material del Casco",
        options=["ACERO NAVAL", "MADERA"],
        index=0,
        help="Clasificación estructural de la embarcación."
    )

    st.markdown("<br>", unsafe_allow_html=True)
    ejecutar = st.button("🚀 Calcular Predicción")

    # Ficha técnica del modelo
    st.markdown("---")
    with st.expander("📊 Ficha Técnica del Modelo", expanded=True):
        st.markdown("""
        * **Algoritmo:** Regresión Ridge
        * **Regularización ($\alpha$):** `10.0`
        * **Variables:** 4 (2 numéricas, 2 categóricas)
        * **Variable Objetivo:** `TMDESCARGADA`
        """)

# ============================================================
# PANEL PRINCIPAL DE RESULTADOS
# ============================================================
# Crear DataFrame con los valores exactos que espera el pipeline
obs = pd.DataFrame({
    "TMDECLARADA": [tmdeclarada],
    "MES_DESCARGA": [mes_descarga],
    "ZONA": [zona],
    "CASCO": [casco]
})

try:
    prediccion = float(modelo.predict(obs)[0])
    prediccion = max(0.0, prediccion)  # Evitar valores negativos visualmente
    diferencia = prediccion - tmdeclarada
    porcentaje_var = ((prediccion - tmdeclarada) / tmdeclarada * 100) if tmdeclarada > 0 else 0.0

    # --------------------------------------------------------
    # FILA 1: TARJETAS DE INDICADORES (KPIs)
    # --------------------------------------------------------
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Carga Declarada</div>
            <div class="kpi-value">{tmdeclarada:,.2f} <span style="font-size:1rem;">TM</span></div>
            <div class="kpi-sub">Zona {zona} | {casco}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="kpi-card highlight">
            <div class="kpi-title">✨ Predicción Descargada</div>
            <div class="kpi-value accent">{prediccion:,.2f} <span style="font-size:1rem;">TM</span></div>
            <div class="kpi-sub">Estimación del Modelo Ridge</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        signo = "+" if diferencia >= 0 else ""
        color_diff = "#008073" if abs(porcentaje_var) <= 10 else "#D97706"
        st.markdown(f"""
        <div class="kpi-card" style="border-left-color: {color_diff};">
            <div class="kpi-title">Variación Estimada</div>
            <div class="kpi-value" style="color: {color_diff};">{signo}{diferencia:,.2f} <span style="font-size:1rem;">TM</span></div>
            <div class="kpi-sub">{signo}{porcentaje_var:.1f}% respecto a lo declarado</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # --------------------------------------------------------
    # FILA 2: GRÁFICOS INTERACTIVOS Y RESUMEN
    # --------------------------------------------------------
    graf_col1, graf_col2 = st.columns([1.2, 1])

    with graf_col1:
        st.markdown("#### 📊 Comparativa: Declarado vs. Predicho")
        fig_bar = go.Figure(data=[
            go.Bar(
                name="TM Declarada",
                x=["Volumen de Captura"],
                y=[tmdeclarada],
                marker_color="#1B4965",
                text=[f"{tmdeclarada:,.2f} TM"],
                textposition="auto",
                width=0.35
            ),
            go.Bar(
                name="TM Descargada (Predicción)",
                x=["Volumen de Captura"],
                y=[prediccion],
                marker_color="#00A896",
                text=[f"{prediccion:,.2f} TM"],
                textposition="auto",
                width=0.35
            )
        ])
        fig_bar.update_layout(
            barmode="group",
            height=330,
            margin=dict(l=20, r=20, t=30, b=20),
            paper_bgcolor="white",
            plot_bgcolor="white",
            yaxis=dict(title="Toneladas Métricas (TM)", gridcolor="#EEF2F6"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with graf_col2:
        st.markdown("#### 🎯 Indicador de Cumplimiento")
        max_rango = max(tmdeclarada, prediccion, 100) * 1.25
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prediccion,
            delta={"reference": tmdeclarada, "valueformat": ".2f"},
            number={"suffix": " TM", "valueformat": ",.2f"},
            gauge={
                "axis": {"range": [0, max_rango]},
                "bar": {"color": "#00A896"},
                "bgcolor": "#F4F7FA",
                "steps": [
                    {"range": [0, tmdeclarada], "color": "#D8E2DC"}
                ],
                "threshold": {
                    "line": {"color": "#0A2540", "width": 4},
                    "thickness": 0.75,
                    "value": tmdeclarada
                }
            }
        ))
        fig_gauge.update_layout(
            height=330,
            margin=dict(l=25, r=25, t=40, b=20),
            paper_bgcolor="white"
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    # --------------------------------------------------------
    # FILA 3: TABLA DE REGISTRO ENVIADO AL PIPELINE
    # --------------------------------------------------------
    with st.expander("🔍 Ver vector de entrada procesado por el modelo", expanded=False):
        st.dataframe(obs, use_container_width=True, hide_index=True)

except Exception as e:
    st.error("⚠️ Ocurrió un error al procesar la predicción con los parámetros seleccionados.")
    st.exception(e)

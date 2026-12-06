from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy import stats
import streamlit as st

st.set_page_config(
    page_title="Dashboard CNC — Carlos Santiago Gaviria Diaz",
    layout="wide",
)

URL_STREAMLIT = "https://dashboard-cnc-tarea4-carlosgaviria-gjn9ygp5exnf8dw6gmcgtf.streamlit.app"
URL_GITHUB = "https://github.com/CarlosGaviriaD/dashboard-cnc-tarea4-CarlosGaviria"

CSV_NAME = "Monitoreo y Detección de Fallas en Mecanizado CNC (Acelerómetros y Corriente).csv"
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / CSV_NAME
IMG_PATH = BASE_DIR / "captura_dashboard.png"


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


if not CSV_PATH.exists():
    st.error(f"No se encontró el archivo `{CSV_NAME}` en `{BASE_DIR}`.")
    st.stop()

df = load_data(CSV_PATH)
numeric_cols = ["acc_x", "acc_y", "acc_z", "current_amp"]

st.title("Monitoreo y Detección de Fallas en Mecanizado CNC")
st.caption(
    "Dashboard interactivo basado en el EDA de la Tarea 3 (Acelerómetros acc_x, acc_y, acc_z, "
    "corriente current_amp y condición de herramienta tool_condition) · "
    "Elaborado por: Carlos Santiago Gaviria Diaz · Curso: Programación para el análisis de datos (203008069) · UNAD"
)

# --- Sidebar: Filtros interactivos ---
with st.sidebar:
    st.header("Filtros")
    st.markdown(
        "**Autor:** Carlos Santiago Gaviria Diaz  \n"
        "**Curso:** Programación para el análisis de datos (203008069) — UNAD"
    )
    st.divider()

    conditions = sorted(df["tool_condition"].dropna().unique().tolist())
    selected_conditions = st.multiselect(
        "Condición de la herramienta (tool_condition)",
        options=conditions,
        default=conditions,
    )

    slider_var = st.selectbox(
        "Variable numérica para el slider",
        options=numeric_cols,
        index=3,
    )

    min_val = float(df[slider_var].min())
    max_val = float(df[slider_var].max())
    step_val = round((max_val - min_val) / 100.0, 4) if max_val > min_val else 0.01

    selected_range = st.slider(
        f"Rango de {slider_var}",
        min_value=min_val,
        max_value=max_val,
        value=(min_val, max_val),
        step=step_val,
    )

if selected_conditions:
    filtered_df = df[
        (df["tool_condition"].isin(selected_conditions))
        & (df[slider_var] >= selected_range[0])
        & (df[slider_var] <= selected_range[1])
    ]
else:
    filtered_df = df.iloc[0:0]

# ==============================================================================
# COMPONENTE 1: Exploración de datos y visualizaciones del EDA
# ==============================================================================
st.header("1. Exploración de datos")

if filtered_df.empty:
    st.warning("No hay registros con los filtros seleccionados. Ajusta la condición o el rango numérico.")
    st.stop()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Conteo de registros", f"{len(filtered_df):,}")
m2.metric(f"Media ({slider_var})", f"{filtered_df[slider_var].mean():.3f}")
m3.metric(f"Desviación estándar ({slider_var})", f"{filtered_df[slider_var].std():.3f}")
m4.metric("Media corriente (A)", f"{filtered_df['current_amp'].mean():.3f}")

st.subheader("Tabla filtrable de registros")
st.dataframe(filtered_df, use_container_width=True)

st.header("2. Visualizaciones")
st.caption("Gráficos interactivos del análisis exploratorio actualizables según los filtros de la barra lateral.")

g1, g2, g3 = st.columns(3)

with g1:
    st.subheader("Frecuencia por condición")
    fig1, ax1 = plt.subplots(figsize=(5, 3.8))
    counts = filtered_df["tool_condition"].value_counts()
    sns.barplot(x=counts.index, y=counts.values, ax=ax1)
    ax1.set_xlabel("Condición de herramienta")
    ax1.set_ylabel("Conteo de registros")
    ax1.set_title("Distribución por condición de herramienta")
    st.pyplot(fig1)
    plt.close(fig1)

with g2:
    st.subheader("Distribución por caja")
    box_var = st.selectbox("Variable del diagrama de caja", options=numeric_cols, index=3, key="box_var")
    fig2, ax2 = plt.subplots(figsize=(5, 3.8))
    sns.boxplot(data=filtered_df, x="tool_condition", y=box_var, ax=ax2)
    ax2.set_xlabel("Condición de herramienta")
    ax2.set_ylabel(box_var)
    ax2.set_title(f"{box_var} según tool_condition")
    st.pyplot(fig2)
    plt.close(fig2)

with g3:
    st.subheader("Relación entre variables")
    x_var = st.selectbox("Eje X", options=numeric_cols, index=2, key="scatter_x")
    y_var = st.selectbox("Eje Y", options=numeric_cols, index=3, key="scatter_y")
    fig3, ax3 = plt.subplots(figsize=(5, 3.8))
    sns.scatterplot(data=filtered_df, x=x_var, y=y_var, hue="tool_condition", alpha=0.65, ax=ax3)
    ax3.set_xlabel(x_var)
    ax3.set_ylabel(y_var)
    ax3.set_title(f"{y_var} frente a {x_var}")
    st.pyplot(fig3)
    plt.close(fig3)

# ==============================================================================
# COMPONENTE 2: Validación estadística y hallazgos para audiencia no técnica
# ==============================================================================
st.header("3. Validación estadística")

normal_curr = df.loc[df["tool_condition"] == "Normal", "current_amp"].dropna()
non_normal_curr = df.loc[df["tool_condition"] != "Normal", "current_amp"].dropna()

if len(normal_curr) > 1 and len(non_normal_curr) > 1:
    t_stat, p_val = stats.ttest_ind(normal_curr, non_normal_curr, equal_var=False)
    v1, v2 = st.columns(2)
    v1.metric("Estadístico t (Normal vs. No Normal en current_amp)", f"{t_stat:.4f}")
    v2.metric("Valor p (prueba t de Welch)", f"{p_val:.4e}")

    if p_val < 0.05:
        st.info(
            "**Interpretación en lenguaje claro:** Al comparar el consumo de corriente eléctrica entre los "
            "cortes en estado normal y los cortes con desgaste o inestabilidad, la diferencia promedio observada "
            "destaca por encima de las fluctuaciones habituales del proceso. En palabras sencillas, la corriente "
            "muestra un comportamiento distinto según el estado de la herramienta, aunque un cambio puntual en la "
            "corriente no basta por sí solo para diagnosticar una falla exacta sin revisar las condiciones de trabajo."
        )
    else:
        st.info(
            "**Interpretación en lenguaje claro:** Al comparar el consumo promedio de corriente eléctrica entre los "
            "registros de operación normal y los registros con desgaste o inestabilidad, la diferencia observada "
            "es pequeña frente a la variabilidad natural de los datos. Esto significa que la corriente promedio "
            "por sí sola no separa de forma contundente ambos grupos, por lo que conviene combinarla con las "
            "vibraciones y la revisión física de la herramienta."
        )

st.header("4. Hallazgos — Acerca del análisis")

st.markdown(
    """
    #### ¿Qué analicé?
    Analicé 1.000 mediciones de un proceso de mecanizado CNC que registran la corriente eléctrica usada por
    el equipo, el movimiento y vibración en tres ejes (`acc_x`, `acc_y`, `acc_z`) y el estado de la herramienta
    (`Normal`, desgaste e inestabilidad). Este tablero traduce los resultados del análisis exploratorio de la
    Tarea 3 a un formato visual y directo para supervisores, jefes de planta y personal técnico que no
    necesitan revisar código ni fórmulas estadísticas.

    #### ¿Qué encontré?
    La mayor parte de las mediciones corresponde a una operación normal de la herramienta, mientras que un
    grupo menor refleja situaciones de desgaste e inestabilidad. En los gráficos se aprecia que los valores
    se concentran en franjas amplias con algunos picos o valores extremos, y que el promedio de corriente no
    cambia drásticamente entre grupos, aunque sí aparecen registros atípicos que llaman la atención.

    #### ¿Qué significa?
    Para la operación diaria, significa que vigilar la corriente y las vibraciones ofrece señales útiles sobre
    cómo se está comportando el maquinado, pero depender de un único promedio o de una sola lectura aislada
    puede llevar a conclusiones incompletas. Una variación en los sensores es una señal de seguimiento, no una
    prueba automática de causa y efecto sobre el estado de la máquina.

    #### ¿Qué se recomendaría?
    Se recomienda utilizar este tablero como herramienta de apoyo para filtrar y revisar con mayor frecuencia
    los casos de desgaste e inestabilidad, definir rutinas de inspección física de la herramienta cuando se
    detecten valores extremos y complementar las alertas de los sensores con el criterio del operario y el
    mantenimiento programado.
    """
)

nh1, nh2 = st.columns(2)
with nh1:
    st.subheader("¿Cuántos registros hay en cada estado de la herramienta?")
    fig_n1, ax_n1 = plt.subplots(figsize=(5.5, 3.5))
    order_cond = filtered_df["tool_condition"].value_counts().index
    sns.countplot(data=filtered_df, x="tool_condition", order=order_cond, ax=ax_n1)
    ax_n1.set_xlabel("Estado de la herramienta")
    ax_n1.set_ylabel("Número de mediciones")
    ax_n1.set_title("Cantidad de mediciones por estado de la herramienta")
    st.pyplot(fig_n1)
    plt.close(fig_n1)

with nh2:
    st.subheader("¿Cómo se comportan los amperios según el estado?")
    fig_n2, ax_n2 = plt.subplots(figsize=(5.5, 3.5))
    sns.boxplot(data=filtered_df, x="tool_condition", y="current_amp", order=order_cond, ax=ax_n2)
    ax_n2.set_xlabel("Estado de la herramienta")
    ax_n2.set_ylabel("Corriente eléctrica (amperios)")
    ax_n2.set_title("Rango de corriente eléctrica por estado de la herramienta")
    st.pyplot(fig_n2)
    plt.close(fig_n2)

# ==============================================================================
# COMPONENTE 3: Despliegue en Streamlit Community Cloud, Repositorio y Evidencia
# ==============================================================================
st.divider()
st.header("5. Componente 3 — Despliegue en la nube y evidencias")

st.markdown(
    f"""
    Esta aplicación fue desarrollada como extensión comunicativa del EDA de la Tarea 3 y desplegada
    públicamente en **Streamlit Community Cloud** a partir del repositorio en GitHub.

    * **Dashboard publicado (Streamlit Community Cloud):** [{URL_STREAMLIT}]({URL_STREAMLIT})
    * **Repositorio público (GitHub):** [{URL_GITHUB}]({URL_GITHUB})
    """
)

if IMG_PATH.exists():
    st.subheader("Evidencia visual del dashboard en funcionamiento")
    st.image(str(IMG_PATH), caption="Captura del dashboard CNC en ejecución", use_container_width=True)
else:
    st.caption(
        "Si deseas mostrar la captura de pantalla directamente dentro de este apartado en la app, "
        "sube la imagen al repositorio con el nombre `captura_dashboard.png`."
    )

# ==============================================================================
# EJERCICIOS DE IA (T4-A, T4-B, T4-C) Y BITÁCORA DE TRAZABILIDAD
# ==============================================================================
st.divider()
st.header("6. Ejercicios de IA (T4-A, T4-B y T4-C) y trazabilidad")

with st.expander("Ejercicio T4-A — Arquitectura y depuración del código del dashboard"):
    st.markdown(
        """
        * **Prompt utilizado:** *"Actúa como revisor técnico en Python y Streamlit. Revisa una aplicación en
          Streamlit que carga un CSV de monitoreo CNC (`acc_x`, `acc_y`, `acc_z`, `current_amp`,
          `tool_condition`), filtra por condición y rango numérico, calcula métricas descriptivas, muestra
          gráficos con Matplotlib/Seaborn y realiza una prueba t de Welch (`scipy.stats.ttest_ind`).
          Identifica riesgos de caché, filtros vacíos, cierre de figuras y despliegue en Streamlit Community Cloud."*
        * **Síntesis de la respuesta de la IA:** Sugirió usar `@st.cache_data` para la lectura del CSV,
          validar `filtered_df.empty` antes de calcular métricas o graficar, cerrar explícitamente las figuras
          (`plt.close(fig)`) para evitar fugas de memoria y resolver rutas relativas con `pathlib.Path`.
        * **Evaluación crítica y validación propia:** Se verificó el funcionamiento en el despliegue real en
          Streamlit Community Cloud y se comprobó que al quedar `filtered_df` vacío el flujo se detenga con
          `st.stop()` tras mostrar una advertencia clara.
        """
    )

with st.expander("Ejercicio T4-B — Comunicación de resultados a audiencia no técnica"):
    st.markdown(
        """
        * **Prompt utilizado:** *"Redacta una explicación clara y sin jerga estadística excesiva para jefes de
          planta y mantenimiento sobre un conjunto de 1.000 registros de mecanizado CNC (`Normal`, `Wear`,
          `Instability`) con variables `acc_x`, `acc_y`, `acc_z` y `current_amp`, incluyendo la comparación de
          corriente entre operación normal y no normal mediante prueba t de Welch. Evita presentar una
          diferencia estadística como causalidad absoluta de falla."*
        * **Síntesis de la respuesta de la IA:** Propuso estructurar la comunicación en cuatro preguntas
          operativas (*¿Qué analicé?*, *¿Qué encontré?*, *¿Qué significa?* y *¿Qué se recomendaría?*) y
          presentar las variaciones de sensores como señal de seguimiento complementaria a la revisión física.
        * **Evaluación crítica y validación propia:** Se contrastó el texto con los datos del dataset y se
          precisó que la prueba *t* de Welch compara medias de `current_amp` entre `Normal` y el resto de
          registros (`!= "Normal"`), manteniendo precaución frente a inferencias causales apresuradas.
        """
    )

with st.expander("Ejercicio T4-C — Límites metodológicos, sesgos y trazabilidad"):
    st.markdown(
        """
        * **Prompt utilizado:** *"Evalúa las limitaciones metodológicas y posibles sesgos de interpretar un
          tablero interactivo de 1.000 mediciones de mecanizado CNC (`Normal`, `Wear`, `Instability`) con
          filtros dinámicos y prueba t de Welch. Señala qué información falta para un diagnóstico industrial
          confiable y cómo documentar la trazabilidad del uso de IA."*
        * **Síntesis de la respuesta de la IA:** Señaló el desbalance de clases en el conjunto de datos, la
          sensibilidad de promedios y pruebas *t* ante valores atípicos, la falta de contexto secuencial o
          temporal explícito y la importancia de registrar prompts, cambios aplicados y revisión humana.
        * **Evaluación crítica y validación propia:** Se verificó la distribución de registros por condición
          en el dataset y se consolidó la bitácora de trazabilidad vinculando cada ejercicio con su
          validación en código y despliegue.
        """
    )

st.subheader("Bitácora de trazabilidad del uso de IA")
st.markdown(
    """
    | ID | Ejercicio | Rol del apoyo de IA | Validación / ajuste propio | Evidencia |
    | :--- | :--- | :--- | :--- | :--- |
    | **T4-A** | Código y despliegue | Estructura de `app.py`, caché, rutas y gráficos | Verificación de rutas, `filtered_df.empty` y prueba en nube | App en Streamlit y repo `CarlosGaviriaD/dashboard-cnc-tarea4-CarlosGaviria` |
    | **T4-B** | Audiencia no técnica | Redacción divulgativa y estructura de hallazgos | Precisión sobre prueba *t* de Welch y cautela causal | Secciones 3 y 4 del dashboard |
    | **T4-C** | Crítica y trazabilidad | Identificación de sesgos, límites y bitácora | Contraste con datos y consolidación de trazabilidad | Sección 6 del dashboard y cuaderno de entrega |
    """
)

# ==============================================================================
# REFERENCIAS BIBLIOGRÁFICAS (FORMATO APA 7.ª EDICIÓN)
# ==============================================================================
st.divider()
st.header("7. Referencias bibliográficas (APA 7.ª edición)")

st.markdown(
    """
    * Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90–95. https://doi.org/10.1109/MCSE.2007.55
    * McKinney, W. (2010). Data structures for statistical computing in Python. En S. van der Walt & J. Millman (Eds.), *Proceedings of the 9th Python in Science Conference* (pp. 56–61). https://doi.org/10.25080/Majora-92bf1922-00a
    * Streamlit Inc. (s. f.). *Streamlit documentation*. https://docs.streamlit.io/
    * Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T., Cournapeau, D., Burovski, E., Peterson, P., Weckesser, W., Bright, J., van der Walt, S. J., Brett, M., Wilson, J., Millman, K. J., Mayorov, N., Nelson, A. R. J., Jones, E., Kern, R., … SciPy 1.0 Contributors. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods*, 17(3), 261–272. https://doi.org/10.1038/s41592-019-0686-2
    * Waskom, M. L. (2021). seaborn: Statistical data visualization. *Journal of Open Source Software*, 6(60), 3021. https://doi.org/10.21105/joss.03021
    """
)

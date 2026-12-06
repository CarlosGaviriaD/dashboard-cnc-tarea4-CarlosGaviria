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

CSV_NAME = "Monitoreo y Detección de Fallas en Mecanizado CNC (Acelerómetros y Corriente).csv"
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / CSV_NAME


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
    st.markdown("**Autor:** Carlos Santiago Gaviria Diaz  \n**Curso:** Programación para el análisis de datos (203008069) — UNAD")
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

# --- Sección 1: Exploración de datos ---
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

# --- Sección 2: Visualizaciones ---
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

# --- Sección 3: Validación estadística ---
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

# --- Sección 4: Hallazgos / Acerca del análisis ---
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
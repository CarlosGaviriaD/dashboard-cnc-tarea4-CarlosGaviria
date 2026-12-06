# Monitoreo y Detección de Fallas en Mecanizado CNC

Dashboard interactivo desarrollado en **Streamlit** como extensión comunicativa del análisis exploratorio de datos (EDA) de la Tarea 3, orientado a facilitar la lectura de variables de aceleración (`acc_x`, `acc_y`, `acc_z`), corriente eléctrica (`current_amp`) y condición de herramienta (`tool_condition`) a audiencias no técnicas.

El conjunto de datos reúne 1.000 mediciones de un proceso de mecanizado CNC clasificadas en operación normal (`Normal`), desgaste (`Wear`) e inestabilidad (`Instability`). Presentar esta información de forma visual e interactiva permite que responsables de producción y mantenimiento exploren rangos de operación y detecten comportamientos atípicos sin necesidad de revisar código o tablas crudas.

## Enlace al dashboard publicado
* **Dashboard en Streamlit Community Cloud:** https://dashboard-cnc-tarea4-carlosgaviria-gjn9ygp5exnf8dw6gmcgtf.streamlit.app

## Captura de pantalla
![Dashboard en funcionamiento](captura_dashboard.png)

## Hallazgos principales del EDA
* La mayoría de los registros corresponden a la condición **Normal** (704), seguidos por **Wear** (190) e **Instability** (106).
* Los filtros interactivos por condición de herramienta y rango numérico permiten comparar rápidamente el comportamiento de la corriente y los ejes de aceleración.
* La validación estadística y los diagramas de caja ayudan a contrastar diferencias entre condiciones y detectar valores atípicos.
* El monitoreo continuo sirve como apoyo preventivo que debe complementarse con la inspección física de la herramienta.

## Instalación y ejecución local
1. Clona o descarga este repositorio en tu equipo.
2. Abre una terminal en la carpeta del proyecto e instala las dependencias:
   ```bash
   pip install -r requirements.txt

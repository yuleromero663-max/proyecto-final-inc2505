""Proyecto final INC-2505: análisis integral de parcelas agrícolas (datos simulados)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Evaluación final INC-2505", page_icon="🌱", layout="wide")
sns.set_theme(style="whitegrid")

@st.cache_data
def generar_datos(n=240, seed=42):
    rng = np.random.default_rng(seed)
    riego = rng.uniform(105, 295, n)
    fertilizante = rng.uniform(55, 155, n)
    tratamiento = rng.choice(["A - Tradicional", "B - Bioestimulante"], n, replace=True)
    rendimiento = (5 + .035 * riego + .020 * fertilizante
                   + 1.8 * (tratamiento == "B - Bioestimulante")
                   + rng.normal(0, 1.0, n))
    df = pd.DataFrame({
        "parcela_id": np.arange(1, n+1),
        "riego_m3_ha": np.round(riego, 2),
        "fertilizante_kg_ha": np.round(fertilizante, 2),
        "tratamiento": tratamiento,
        "rendimiento_t_ha": np.round(rendimiento, 2),
    })
    # Problemas simulados e intencionales para demostrar gestión de calidad.
    faltantes_riego = rng.choice(n, size=9, replace=False)
    faltantes_fert = rng.choice(np.setdiff1d(np.arange(n), faltantes_riego), size=9, replace=False)
    df.loc[faltantes_riego, "riego_m3_ha"] = np.nan
    df.loc[faltantes_fert, "fertilizante_kg_ha"] = np.nan
    idx_riego = rng.choice(np.setdiff1d(np.arange(n), np.r_[faltantes_riego, faltantes_fert]), 4, replace=False)
    restantes = np.setdiff1d(np.arange(n), np.r_[faltantes_riego, faltantes_fert, idx_riego])
    idx_fert = rng.choice(restantes, 4, replace=False)
    df.loc[idx_riego, "riego_m3_ha"] *= 3
    df.loc[idx_fert, "fertilizante_kg_ha"] *= 3
    return df

@st.cache_data
def limpiar(df):
    limpio = df.copy()
    vars_ = ["riego_m3_ha", "fertilizante_kg_ha"]
    registro = []
    for campo in vars_:
        cantidad_nulos = int(limpio[campo].isna().sum())
        mediana = float(limpio[campo].median())
        limpio[campo] = limpio[campo].fillna(mediana)
        q1, q3 = limpio[campo].quantile([.25, .75])
        iqr = q3 - q1
        minimo, maximo = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        anomalias = int(((limpio[campo] < minimo) | (limpio[campo] > maximo)).sum())
        limpio[campo] = limpio[campo].clip(lower=minimo, upper=maximo)
        registro.append({"Variable": campo, "Nulos imputados": cantidad_nulos,
                         "Mediana imputada": round(mediana, 2), "Anomalías IQR": anomalias,
                         "Límite inferior": round(minimo,2), "Límite superior": round(maximo,2)})
    return limpio, pd.DataFrame(registro)

@st.cache_data
def inferencia(df):
    a = df.loc[df.tratamiento == "A - Tradicional", "rendimiento_t_ha"].to_numpy()
    b = df.loc[df.tratamiento == "B - Bioestimulante", "rendimiento_t_ha"].to_numpy()
    t_result = stats.ttest_ind(b, a, equal_var=False, alternative="greater")
    diff = b.mean() - a.mean()
    v_a, v_b = a.var(ddof=1)/len(a), b.var(ddof=1)/len(b)
    ee = np.sqrt(v_a + v_b)
    gl = (v_a+v_b)**2/(v_a**2/(len(a)-1)+v_b**2/(len(b)-1))
    critico = stats.t.ppf(.975, gl)
    ic = (diff-critico*ee, diff+critico*ee)
    lr = stats.linregress(df.riego_m3_ha, df.rendimiento_t_ha)
    return {"a": float(a.mean()), "b": float(b.mean()), "diferencia": float(diff),
            "t": float(t_result.statistic), "p": float(t_result.pvalue),
            "ic": ic, "gl": float(gl), "regresion": lr, "n_a":len(a), "n_b":len(b)}

@st.cache_data
def agrupacion(df):
    campos = ["riego_m3_ha", "fertilizante_kg_ha"]
    escalador = StandardScaler()
    X = escalador.fit_transform(df[campos])
    ks = list(range(2,7))
    siluetas=[]
    for k in ks:
        etiquetas = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
        siluetas.append(float(silhouette_score(X, etiquetas)))
    mejor_k = ks[int(np.argmax(siluetas))]
    modelo = KMeans(n_clusters=mejor_k, random_state=42, n_init=10)
    resultado = df.copy()
    resultado["cluster"] = modelo.fit_predict(X)
    centros = escalador.inverse_transform(modelo.cluster_centers_)
    perfiles = (resultado.groupby("cluster")
        .agg(parcelas=("parcela_id","count"),
             riego_promedio=("riego_m3_ha","mean"),
             fertilizante_promedio=("fertilizante_kg_ha","mean"),
             rendimiento_promedio=("rendimiento_t_ha","mean"))
        .round(2).reset_index())
    def decision(f):
        if f.riego_promedio > 230:
            return "Auditar pérdidas y ajustar programación de riego"
        if f.fertilizante_promedio > 125:
            return "Evaluar dosificación y análisis de suelo"
        return "Mantener monitoreo y verificar eficiencia"
    perfiles["acción_propuesta"] = perfiles.apply(decision, axis=1)
    return resultado, perfiles, pd.DataFrame({"k":ks,"silueta":siluetas}), centros, mejor_k, X

raw = generar_datos()
limpio, tabla_limpieza = limpiar(raw)
info = inferencia(limpio)
segmentado, perfiles, silueta_df, centroides, kopt, X_escalado = agrupacion(limpio)

st.title("🌱 Optimización del riego y segmentación agrícola")
st.caption("Proyecto final INC-2505 · Unidades 1–6 · Datos simulados, NO mediciones reales")
st.markdown("**Pregunta de decisión:** ¿cómo priorizar acciones de riego y fertilización, y qué evidencia existe sobre el rendimiento del bioestimulante B?")

st.sidebar.header("🔐 Privacidad")
st.sidebar.success("Vista protegida: resumen por grupos")
mostrar_detalle_demo = st.sidebar.checkbox(
    "Mostrar registros individuales simulados",
    value=False,
    help="Solo para explicar el ejercicio. No utilices esta opción como mecanismo de seguridad para datos reales.",
)
with st.sidebar.expander("Aviso de privacidad y uso de datos"):
    st.markdown(
        "**Origen:** 240 parcelas ficticias creadas mediante NumPy. "
        "**Datos personales:** los nombres y lugares del registro demostrativo son ficticios; no escribas datos reales. "
        "**Publicación:** se muestran resúmenes por defecto y el CSV descargable contiene "
        "solamente estadísticas por grupo. **Limitación:** ocultar una tabla en la interfaz "
        "no sustituye autenticación, permisos ni controles de seguridad en una aplicación real. "
        "El alojamiento web podría procesar datos técnicos conforme a sus propias políticas."
    )
st.sidebar.divider()
st.sidebar.header("🔎 Filtros interactivos")
trat = st.sidebar.selectbox("Tratamiento", ["Todos", "A - Tradicional", "B - Bioestimulante"])
clu = st.sidebar.selectbox("Segmento K-Means", ["Todos"] + sorted(segmentado.cluster.unique().tolist()))
vista = segmentado.copy()
if trat != "Todos": vista = vista[vista.tratamiento == trat]
if clu != "Todos": vista = vista[vista.cluster == clu]

m1,m2,m3,m4=st.columns(4)
m1.metric("Parcelas del análisis", len(segmentado))
m2.metric("Rendimiento promedio", f"{segmentado.rendimiento_t_ha.mean():.2f} t/ha")
m3.metric("Clústeres (silueta)", f"{kopt} (máx. {silueta_df.silueta.max():.3f})")
m4.metric("Valor p · B > A", f"{info['p']:.2e}")
st.caption(f"**Vista filtrada:** {len(vista)} parcelas. Las pruebas estadísticas principales se calculan sobre las {len(segmentado)} parcelas, sin filtros, para mantener una base de comparación estable.")

t1,t2,t3,t4,t5,t6,t7 = st.tabs(["U1 · Contexto", "U2 · Exploración", "U3 · Limpieza", "U4 · Inferencia", "U5 · K-Means", "U6 · Dashboard", "🔐 Registro simulado"])

with t1:
    st.subheader("Situación, dataset y consideraciones éticas")
    st.write("Caso original: una cooperativa ficticia necesita clasificar parcelas por recursos utilizados y evaluar un tratamiento agrícola. La fuente es un generador sintético NumPy con semilla 42. No se utilizan datos personales, geolocalizaciones ni datos de productores reales.")
    st.dataframe(pd.DataFrame([
        ["parcela_id", "Entero / identificador", "Identificación técnica, no variable de análisis"],
        ["riego_m3_ha", "Cuantitativo continuo", "Volumen de riego por hectárea"],
        ["fertilizante_kg_ha", "Cuantitativo continuo", "Fertilizante por hectárea"],
        ["tratamiento", "Cualitativo nominal", "Tradicional A o bioestimulante B"],
        ["rendimiento_t_ha", "Cuantitativo continuo", "Producción agrícola por hectárea"],
    ], columns=["Variable", "Tipo", "Significado"]), hide_index=True)
    st.info("Protocolo ético: identificar la fuente sintética; no presentar inferencias como hallazgos de campo; si se reemplazan por datos reales, anonimizar identificadores, restringir acceso y validar consentimiento y calidad de registros.")
    st.markdown("### 🔒 Presentación responsable de la información")
    st.caption(
        "Por defecto se muestran únicamente estadísticas agrupadas por tratamiento y clúster. "
        "El identificador de parcela no es necesario para interpretar el análisis."
    )
    if mostrar_detalle_demo:
        st.warning(
            "Vista de demostración: todos los registros son ficticios y no corresponden "
            "a agricultores ni terrenos reales. Esta opción no protege datos sensibles reales."
        )
        st.dataframe(vista.head(30), use_container_width=True, hide_index=True)
    else:
        resumen_privado = (vista.groupby(["tratamiento", "cluster"], as_index=False)
            .agg(parcelas=("parcela_id", "size"),
                 riego_promedio_m3_ha=("riego_m3_ha", "mean"),
                 fertilizante_promedio_kg_ha=("fertilizante_kg_ha", "mean"),
                 rendimiento_promedio_t_ha=("rendimiento_t_ha", "mean"))
            .round(2))
        st.dataframe(resumen_privado, use_container_width=True, hide_index=True)
    with st.expander("📄 Aviso de privacidad del proyecto y condiciones para datos reales"):
        st.markdown("""
        **Responsable del ejercicio:** proyecto académico INC-2505.

        **Finalidad:** demostrar técnicas de exploración, limpieza, inferencia, agrupamiento y visualización.

        **Origen y alcance:** todos los registros se generan localmente en el código con una semilla fija; son datos sintéticos.
        El registro opcional solicita solo nombres y lugares inventados para demostración. No se deben introducir datos reales; los registros del formulario se mantienen solo durante la sesión y no se exportan.

        **Minimización:** el panel muestra resúmenes por defecto, evita publicar identificadores en el CSV y
        limita las exportaciones a estadísticas agregadas.

        **Si se emplearan datos reales:** se necesitaría definir responsable y finalidades específicas,
        proporcionar el aviso de privacidad aplicable, justificar el tratamiento de datos,
        obtener las autorizaciones que correspondan, implementar controles de acceso y seguridad,
        y evaluar el riesgo de reidentificación.

        **Importante:** esta vista es educativa. Las opciones de visualización no son un control de seguridad
        para archivos confidenciales. La plataforma de alojamiento puede gestionar información técnica
        bajo sus políticas de servicio.
        """)

with t2:
    st.subheader("Exploración descriptiva, IQR y comparaciones")
    variable = st.selectbox("Variable a explorar", ["riego_m3_ha","fertilizante_kg_ha","rendimiento_t_ha"])
    datos = raw[variable].dropna()
    q1,q3 = datos.quantile([.25,.75]);iqr=q3-q1
    limites = (q1-1.5*iqr, q3+1.5*iqr)
    st.dataframe(pd.DataFrame({"Medida":["Media","Mediana","Desviación muestral","Rango","Q1","Q3","IQR","Atípicos (Tukey)"],
           "Valor":[datos.mean(),datos.median(),datos.std(ddof=1),datos.max()-datos.min(),q1,q3,iqr,((datos<limites[0])|(datos>limites[1])).sum()]}), hide_index=True)
    c1,c2=st.columns(2)
    with c1:
        fig,ax=plt.subplots(figsize=(7,4));sns.histplot(data=raw,x=variable,kde=True,ax=ax);ax.set_title("Histograma antes de limpiar");st.pyplot(fig);plt.close(fig)
    with c2:
        fig,ax=plt.subplots(figsize=(7,4));sns.boxplot(data=raw,x="tratamiento",y=variable,ax=ax);ax.set_title("Caja por tratamiento (sin limpieza)");ax.tick_params(axis="x",rotation=15);st.pyplot(fig);plt.close(fig)
    st.write("**Interpretación:** la mediana es resistente a valores extremos. La regla de Tukey identifica observaciones fuera de Q1 − 1.5·IQR y Q3 + 1.5·IQR; no implica automáticamente que sean mediciones erróneas. Las cajas permiten comparar la distribución entre tratamientos.")

with t3:
    st.subheader("Calidad: imputación, capping y StandardScaler")
    st.write("Se simulan 18 datos ausentes y 8 mediciones atípicas intencionales para comprobar el efecto de la limpieza. Primero se imputa cada variable con su mediana; luego se aplica capping con límites de Tukey. El escalamiento z-score se usa para calcular distancias de K-Means.")
    st.dataframe(tabla_limpieza, hide_index=True, use_container_width=True)
    c1,c2=st.columns(2)
    with c1:
        st.write("**Antes de la limpieza**")
        st.dataframe(raw[["riego_m3_ha","fertilizante_kg_ha"]].describe().round(2))
    with c2:
        st.write("**Después de la limpieza**")
        st.dataframe(limpio[["riego_m3_ha","fertilizante_kg_ha"]].describe().round(2))
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    sns.boxplot(data=raw[["riego_m3_ha","fertilizante_kg_ha"]],ax=axs[0]);axs[0].set_title("Antes")
    sns.boxplot(data=limpio[["riego_m3_ha","fertilizante_kg_ha"]],ax=axs[1]);axs[1].set_title("Después")
    for ax in axs:ax.tick_params(axis="x",rotation=15)
    st.pyplot(fig);plt.close(fig)
    st.write("**Comprobación del z-score:** media de variables transformadas",np.round(X_escalado.mean(axis=0),3),"; desviación estándar",np.round(X_escalado.std(axis=0),3))
    st.info("Se eligió la mediana por su robustez ante extremos; el capping limita observaciones plausiblemente anómalas sin eliminarlas; z-score evita que la variable con mayor escala domine la distancia euclidiana.")

with t4:
    st.subheader("Prueba t, IC 95 %, regresión simple y correlación de Pearson")
    st.write("**Hipótesis unilateral:** H₀: μB − μA ≤ 0; H₁: μB − μA > 0. Se aplica t de Welch a dos grupos independientes (α = 0.05).")
    st.dataframe(pd.DataFrame([{"Media A":info['a'],"Media B":info['b'],"Diferencia B−A":info['diferencia'],"t Welch":info['t'],"Valor p unilateral":info['p'],"IC95% inferior":info['ic'][0],"IC95% superior":info['ic'][1]}]).round(5),hide_index=True)
    st.success("Se rechaza H₀: hay evidencia de mayor media en B en estos datos simulados." if info['p']<.05 else "No se rechaza H₀: evidencia insuficiente para mayor media en B.")
    st.write("El IC bilateral del 95 % expresa un rango plausible para la diferencia de medias. El valor p no representa la probabilidad de que H₀ sea verdadera.")
    lr=info["regresion"]
    st.write(f"**Regresión lineal simple:** rendimiento = {lr.intercept:.3f} + {lr.slope:.4f} × riego; Pearson r = {lr.rvalue:.4f}; R² = {lr.rvalue**2:.4f}; p = {lr.pvalue:.2e}.")
    fig,ax=plt.subplots(figsize=(8,4));sns.regplot(data=limpio,x="riego_m3_ha",y="rendimiento_t_ha",ci=95,scatter_kws={"alpha":.5},ax=ax);ax.set_title("Regresión lineal simple: riego vs rendimiento");st.pyplot(fig);plt.close(fig)
    st.warning("Supuestos y límites: la prueba de Welch supone independencia; la t es relativamente robusta con estos tamaños, pero las distribuciones deben revisarse. La regresión simple no controla fertilizante ni tratamiento. Son datos simulados: correlación no implica causalidad ni efecto agrícola demostrado.")

with t5:
    st.subheader("K-Means: selección de k, centroides y recomendaciones")
    st.write("Se agrupan parcelas según dos variables normalizadas: riego y fertilizante. Se comparan k=2…6 y se selecciona el máximo coeficiente de silueta.")
    c1,c2=st.columns(2)
    with c1:
        fig,ax=plt.subplots(figsize=(6,4));sns.lineplot(data=silueta_df,x="k",y="silueta",marker="o",ax=ax);ax.axvline(kopt,linestyle="--",color="red");ax.set_title(f"Elección de k · mejor={kopt}");st.pyplot(fig);plt.close(fig)
    with c2:
        fig,ax=plt.subplots(figsize=(6,4));sns.scatterplot(data=segmentado,x="riego_m3_ha",y="fertilizante_kg_ha",hue="cluster",palette="deep",ax=ax)
        ax.scatter(centroides[:,0],centroides[:,1],marker="X",s=200,c="black",label="Centroides");ax.set_title("Grupos de consumo");st.pyplot(fig);plt.close(fig)
    st.dataframe(perfiles,use_container_width=True,hide_index=True)
    st.write("Los números de clúster son arbitrarios. Sus nombres operativos se asignan a partir de promedios de consumo. Estas estrategias son recomendaciones exploratorias, no prescripciones agronómicas.")

with t6:
    st.subheader("Dashboard ejecutivo · de datos a decisiones")
    st.write("**Historia del análisis:** partimos de datos sintéticos con errores, corregimos ausencias y extremos, verificamos asociaciones, comparamos tratamientos y detectamos perfiles distintos de consumo. El objetivo es priorizar dónde investigar eficiencia de recursos.")
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    sns.histplot(data=limpio,x="rendimiento_t_ha",hue="tratamiento",kde=True,ax=axes[0,0]);axes[0,0].set_title("Rendimiento por tratamiento")
    sns.regplot(data=limpio,x="riego_m3_ha",y="rendimiento_t_ha",ci=95,ax=axes[0,1],scatter_kws={"alpha":.3});axes[0,1].set_title("Asociación riego–rendimiento")
    sns.scatterplot(data=segmentado,x="riego_m3_ha",y="fertilizante_kg_ha",hue="cluster",ax=axes[1,0],legend=False);axes[1,0].scatter(centroides[:,0],centroides[:,1],c="black",s=130,marker="X");axes[1,0].set_title("Segmentos K-Means")
    sns.barplot(data=perfiles,x="cluster",y="parcelas",ax=axes[1,1]);axes[1,1].set_title("Parcelas por segmento")
    fig.tight_layout();st.pyplot(fig);plt.close(fig)
    st.markdown(f"**Hallazgos globales:** diferencia B−A = **{info['diferencia']:.2f} t/ha** (p={info['p']:.2e}); **{kopt} segmentos** identificados mediante silueta. Para la intervención se priorizarán auditorías en grupos con mayor consumo de riego y revisión de dosificación en los de fertilización intensiva.")
    st.dataframe(perfiles,hide_index=True,use_container_width=True)
    st.warning("**Recomendación responsable:** realizar mediciones reales y pruebas piloto antes de adoptar decisiones sobre inversión o cambios de tratamiento. Los umbrales de intervención son ilustrativos.")
    st.markdown("#### 🔒 Exportación con minimización de datos")
    st.caption(
        "Para evitar divulgar filas individuales e identificadores, la descarga pública "
        "incluye solamente estadísticas por tratamiento y segmento."
    )
    exportacion_privada = (segmentado.groupby(["tratamiento", "cluster"], as_index=False)
        .agg(numero_parcelas=("parcela_id", "size"),
             riego_promedio_m3_ha=("riego_m3_ha", "mean"),
             fertilizante_promedio_kg_ha=("fertilizante_kg_ha", "mean"),
             rendimiento_promedio_t_ha=("rendimiento_t_ha", "mean"))
        .round(2))
    st.download_button(
        "🔒 Descargar resumen agregado (CSV)",
        data=exportacion_privada.to_csv(index=False).encode("utf-8-sig"),
        file_name="resumen_agregado_parcelas.csv",
        mime="text/csv",
    )

st.caption("Fuente: simulación propia NumPy (semilla 42). Análisis didáctico · No sustituye estudios de campo.")


with t7:
    st.subheader("🔐 Registro de responsables y ubicaciones simuladas")
    st.write(
        "Este apartado permite relacionar una parcela del ejercicio con un **nombre inventado** "
        "y una **ubicación ficticia**, para explicar cómo una cooperativa podría organizar sus registros "
        "sin publicar información personal real."
    )
    st.warning(
        "⚠️ DEMOSTRACIÓN ACADÉMICA. No introduzcas nombres, direcciones, teléfonos, "
        "coordenadas o datos de personas reales. Los datos que captures no son anónimos "
        "por el simple hecho de utilizar este formulario."
    )
    nombres_ejemplo = [
        (1, "Ana Solís (ficticio)", "Villa Arroyo (ficticia)", "Zona Norte"),
        (2, "Luis Prado (ficticio)", "Campo Verde (ficticia)", "Zona Sur"),
        (3, "María Niebla (ficticio)", "Valle Azul (ficticia)", "Zona Oriente"),
        (4, "Pedro Montes (ficticio)", "Loma Clara (ficticia)", "Zona Poniente"),
        (5, "Elena Ríos (ficticio)", "Monte Dorado (ficticia)", "Zona Centro"),
    ]
    if "registros_demo_parcelas" not in st.session_state:
        st.session_state["registros_demo_parcelas"] = {
            int(pid): {"parcela_id": int(pid), "responsable_ficticio": nombre,
                       "localidad_ficticia": localidad, "zona": zona}
            for pid, nombre, localidad, zona in nombres_ejemplo
        }

    st.markdown("#### Agregar o actualizar un registro ficticio")
    with st.form("form_registro_parcela", clear_on_submit=False):
        col1, col2 = st.columns(2)
        with col1:
            parcela_demo = st.number_input(
                "Número de parcela", min_value=1, max_value=len(segmentado), value=6, step=1,
                help="Identificador de alguna de las 240 parcelas simuladas del análisis."
            )
            nombre_demo = st.text_input(
                "Nombre del responsable (inventado)",
                value="Sofía Robles (ficticio)", max_chars=80,
                help="Utiliza solamente un personaje inventado, nunca una persona real."
            )
        with col2:
            localidad_demo = st.text_input(
                "Localidad (inventada)", value="Pueblo Encino (ficticia)", max_chars=80,
                help="Escribe una localidad ficticia, no una dirección auténtica."
            )
            zona_demo = st.selectbox("Zona del terreno (simulada)",
                ["Zona Norte", "Zona Sur", "Zona Oriente", "Zona Poniente", "Zona Centro"])
        guardar_demo = st.form_submit_button("Guardar registro simulado", type="primary")

    if guardar_demo:
        if not nombre_demo.strip() or not localidad_demo.strip():
            st.error("Escribe un nombre ficticio y una localidad inventada antes de guardar.")
        else:
            identificador = int(parcela_demo)
            st.session_state["registros_demo_parcelas"][identificador] = {
                "parcela_id": identificador,
                "responsable_ficticio": nombre_demo.strip(),
                "localidad_ficticia": localidad_demo.strip(),
                "zona": zona_demo,
            }
            st.success(f"Registro ficticio de la parcela {identificador} agregado o actualizado en esta sesión.")

    st.markdown("#### Registros visibles únicamente en esta sesión")
    registros_df = pd.DataFrame(
        list(st.session_state["registros_demo_parcelas"].values())
    ).sort_values("parcela_id")
    st.dataframe(
        registros_df.rename(columns={
            "parcela_id": "Parcela", "responsable_ficticio": "Responsable ficticio",
            "localidad_ficticia": "Localidad ficticia", "zona": "Zona simulada",
        }), use_container_width=True, hide_index=True,
    )
    st.caption(
        "Estos nombres y lugares no pertenecen a los datos originales de las 240 parcelas. "
        "Solo ilustran un posible directorio. No intervienen en la prueba t, la regresión ni K-Means, "
        "y no se incluyen en el CSV descargable del dashboard."
    )
    if st.button("Restablecer directorio ficticio", type="secondary"):
        st.session_state["registros_demo_parcelas"] = {
            int(pid): {"parcela_id": int(pid), "responsable_ficticio": nombre,
                       "localidad_ficticia": localidad, "zona": zona}
            for pid, nombre, localidad, zona in nombres_ejemplo
        }
        st.rerun()
    with st.expander("¿Qué protección ofrece realmente este ejemplo?"):
        st.markdown(
            "- Los campos son una **demostración** y deben llenarse exclusivamente con información inventada.\n"
            "- Los registros se mantienen en el estado de sesión de Streamlit; "
            "no se guardan en archivos ni en una base de datos del proyecto.\n"
            "- Al cerrar o perder la sesión, los cambios no están garantizados y el directorio vuelve a los ejemplos.\n"
            "- Streamlit procesa la información introducida en su infraestructura. "
            "Por eso no debes utilizar este formulario con datos personales auténticos.\n"
            "- Si un proyecto real manejara nombres y ubicaciones, necesitaría "
            "autenticación, permisos por rol, almacenamiento seguro y un aviso de privacidad adecuado."
        )

# Proyecto final INC-2505 — análisis integral de parcelas agrícolas

Aplicación de Streamlit con seis unidades de análisis: contexto y ética (U1), descriptiva/IQR (U2), imputación/capping/z-score (U3), prueba t + IC 95 % + Pearson y regresión simple (U4), K-Means/silueta/perfiles (U5), dashboard narrativo (U6).

## Ejecutar localmente

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Los datos son **simulados** mediante NumPy (semilla 42). No son mediciones de agricultores reales. Se han incluido anomalías y valores faltantes deliberados para ilustrar técnicas de limpieza.

## Publicar

Crear un repositorio nuevo en GitHub con `app.py`, `requirements.txt` y `README.md`. En Streamlit Community Cloud seleccionar la rama `main` y el archivo principal `app.py`. Compartir la URL `.streamlit.app` en Classroom.

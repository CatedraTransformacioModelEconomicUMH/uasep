# UASEP · Previsión automática

Aplicación para obtener previsiones de series temporales (ventas, pedidos, consumos…) con el método
**UASEP** (*Unsupervised Automated Selection and Ensemble Prediction*), **sin elegir ningún modelo**:
se prueban unas 40 configuraciones de 11 métodos y se combinan automáticamente.

**Demo en línea:** https://uasep-demo.streamlit.app *(datos de ejemplo o no confidenciales)*

> **Si la demo tarda en abrirse.** Está alojada en un servicio gratuito que la pone en reposo cuando nadie
> la usa durante unas horas. Si al entrar ves una pantalla en inglés que dice *«This app has gone to sleep
> due to inactivity»*, pulsa el botón **«Yes, get this app back up!»** y espera uno o dos minutos: la
> aplicación arrancará sola.

Desarrollado en el i-MInD, Universidad Miguel Hernández de Elche, con el apoyo de la Cátedra de
Transformación del Modelo Económico (UMH – Conselleria de Hacienda, Generalitat Valenciana).

---

## Usarla en tu ordenador (recomendado para datos reales)

En tu ordenador, **todo se calcula en local: los datos no salen de él**.

1. Descarga la aplicación: botón verde **Code → Download ZIP** de esta página, y descomprímela.
2. Ábrela con doble clic:
   * **Mac:** `Iniciar UASEP Mac.command`. La primera vez macOS puede avisar de que el archivo viene de
     internet: **clic derecho → Abrir → Abrir**.
   * **Windows:** `Iniciar UASEP Windows.bat`. Si aparece «Windows protegió su PC»:
     **Más información → Ejecutar de todas formas**.
3. La **primera vez** tarda unos minutos: instala automáticamente [`uv`](https://docs.astral.sh/uv/) y
   descarga Python y las librerías necesarias. Después se abre en segundos en el navegador.
   No hace falta tener Python instalado. Para cerrarla, cierra la ventana de terminal.

## Cómo se usa

1. **Tus datos:** un Excel o CSV con una columna de fechas y una o varias de valores
   (mensuales, trimestrales o anuales), o los datos de ejemplo.
2. **Horizonte:** cuántos periodos quieres prever.
3. **Calcular previsión:** entre unos segundos y un minuto.

Resultado: gráfico, tabla con la previsión y rangos orientativos (80 % y 95 %), y descarga en Excel o CSV.

> **Sobre los rangos.** UASEP es un método de previsión puntual. Los rangos se calculan con los errores
> del método en el último tramo de los datos y tienden a quedarse cortos: en las 3.003 series de M3
> cubrieron el valor real el 61 % (80 %) y el 73 % (95 %) de las veces. Son orientativos.

## Contenido

| Archivo | Qué es |
|---|---|
| `app.py` | Interfaz (Streamlit) |
| `uasep/` | Método UASEP en Python (traducción del código R del artículo) |
| `validar_frente_a_R.py` | Compara esta versión con los resultados del código R |
| `datos_ejemplo/` | Datos ficticios de ejemplo |

## Relación con el código R del artículo

* La selección y combinación (matriz de errores, PCA, distancias, ajuste por BIC, 36 combinaciones,
  mediana e intervalos empíricos) traduce línea a línea `UASEP.R`.
* Los conjuntos calibrados de configuraciones son los del artículo (Tabla 5).
* Modelos sobre librerías Python existentes: ETS, ARIMA y TBATS (`statsforecast`), ADAM (`smooth`),
  STL (`statsmodels`). Traducidos desde su código R: Theta de `forecTheta` (con los optimizadores
  Nelder-Mead, L-BFGS-B y SANN, y `otm.arxiv`), Croston/SBA de `tsintermittent`, GRNN de `tsfgrnn`,
  `thetaf` y THieF. NNAR se aproxima con `scikit-learn`.
* En 50 series de M3, la precisión es equivalente a la de R (sMAPE medio 12,90 frente a 13,11) y las
  previsiones difieren en una mediana del 0,7 %.

## Cita

García-Aroca, C., Martínez-Mayoral, M. A., Morales-Socuéllamos, J. y Segura Heras, J. V.
*Robust Automated Ensemble Selection for Time Series Forecasting*. Forecasting (MDPI), en prensa.

## Contacto

asun.mayoral@umh.es · jvsh@umh.es

## Licencia

GNU General Public License v3.0 (ver `LICENSE`).

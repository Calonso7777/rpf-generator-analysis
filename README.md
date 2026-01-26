# TFG - Sistema inteligente para la evaluación de la regulación primaria de frecuencia de turbinas hidráulicas síncronas en redes de potencia

**Título abreviado**  
Análisis Inteligente de la Regulación Primaria de Frecuencia (RPF) en Unidades Hidráulicas

---

## Descripción general

Este repositorio contiene el desarrollo del **Trabajo Final de Grado (TFG)** cuyo objetivo es diseñar e implementar un **sistema inteligente** para la detección, simulación y evaluación automática de la **Regulación Primaria de Frecuencia (RPF)** en unidades hidráulicas síncronas conectadas al sistema eléctrico.

El sistema combina:

- **procesamiento avanzado de series temporales de frecuencia**,
- **modelado físico** (modelo hidráulico HYGOV),
- **técnicas de Inteligencia Artificial supervisada** como segunda capa,
- y una **arquitectura orquestada de agentes** que integra todos los componentes.

El enfoque adoptado es **híbrido físico + IA**, donde:
- el modelo físico aporta interpretabilidad y fundamento ingenieril,
- la IA aporta capacidad de generalización, completado de métricas y análisis automático.

---

## Objetivo general

Desarrollar un sistema inteligente basado en técnicas de Inteligencia Artificial que permita **detectar, analizar y evaluar automáticamente** la respuesta de Regulación Primaria de Frecuencia (RPF) de unidades hidráulicas síncronas, empleando **datos históricos reales de frecuencia** y **datos sintéticos generados mediante el modelo físico HYGOV ante ausencia de datos reales de potencia**.

---

## Objetivos específicos

- Detectar perturbaciones relevantes en series de frecuencia de alta resolución (10 Hz).
- Clasificar eventos según severidad y características dinámicas (prioridades A, B, C).
- Simular la respuesta mecánica de la turbina mediante el modelo hidráulico estándar HYGOV.
- Calcular métricas físicas de RPF:
  - estatismo (droop),
  - tiempos de respuesta (t10, t50, t90),
  - overshoot,
  - ventana cuasi-estacionaria.
- Incorporar modelos de **Inteligencia Artificial supervisada** para:
  - clasificación automática de eventos,
  - estimación de métricas RPF cuando no están disponibles físicamente.
- Integrar todo el flujo en un **pipeline reproducible y orquestado con agentes**.
- Proveer una **interfaz web interactiva** para exploración y análisis de resultados.

---

## Enfoque metodológico

El sistema se apoya en tres capas bien diferenciadas:

### 1. Núcleo físico–algorítmico (determinístico)

Implementado mediante módulos clásicos que realizan:

- preprocesamiento de series de frecuencia,
- detección robusta de eventos,
- simulación física con HYGOV,
- cálculo determinístico de métricas RPF.

Esta capa es **autoexplicativa, trazable y validable** desde el punto de vista ingenieril.

---

### 2. Capa de Inteligencia Artificial (segunda capa)

Sobre los resultados físicos se incorporan modelos supervisados que:

- aprenden patrones a partir de métricas físicas válidas,
- permiten estimar métricas faltantes,
- mejoran la cobertura global del análisis.

La IA **no reemplaza** al modelo físico, sino que lo **complementa**.

---

### 3. Orquestación y automatización

Un **orquestador central (`run_agents.py`)** coordina la ejecución ordenada de:

- detección de eventos,
- simulación física,
- cálculo de métricas,
- inferencia IA,
- persistencia de resultados.

---

## Arquitectura del sistema

El sistema define **tres agentes funcionales**, más un orquestador:

### Agentes definidos

1. **Agente de detección de eventos**
   - Detección física robusta.
   - Clasificación IA de prioridades de evento.

2. **Agente de simulación física**
   - Simulación HYGOV a partir de frecuencia.
   - Generación de potencia sintética asociada a eventos.

3. **Agente de métricas RPF**
   - Cálculo físico de métricas cuando es posible.
   - Estimación IA de métricas faltantes.

### Orquestador

- `run_agents.py`
- Coordina el flujo completo de extremo a extremo.
- Gestiona entradas, salidas y coherencia del pipeline.

---

## Estructura del proyecto

```
TFG
├──agents                                       # Agentes
│   ├──detection_agent.py                          # Agente de detección de eventos
│   ├──metrics_agent.py                            # Agente de métricas RPF
│   └──simulation_agent.py                         # Agente de simulación HYGOV
├──models                                       # Modelos entrenados de IA 
│   ├──detection_feature_list.json                 # Features utilizadas
│   ├──detection_rf_stratkfold.joblib              # Clasificación de prioridad/severidad
│   ├──priority_label_encoder.joblib               # Codificación etiquetas
│   ├──rpf_regression_metadata.json                # Targets, transformaciones, rangos, etc.
│   └──rpf_regression_models.                      # Regresión métricas RPF
├──notebooks                                    # Validaciones y análisis exploratorios
│   ├──00_test_dataset.ipynb                       # Exploración del dataset de frecuencia.
│   ├──01_preprocess_validation.ipynb              # Validación del preprocesamiento 
│   ├──02_exploration_process.ipynb                # Análisis estadístico de la frecuencia
│   ├──03_event_detection_validation.ipynb         # Validación de los eventos detectados
│   ├──04_hygov_model_validation.ipynb             # Análisis de la respuesta del modelo HYGOV
│   ├──05_synthesis_validation.ipynb               # Verificación de datasets combinados
│   ├──06_pipeline_end_to_end.ipynb                # Síntesis integración + const datset IA
│   ├──07_dataset_ia_exploration.ipynb             # Exploración/selección de features dataset
│   ├──08_ia_detection.ipynb                       # Entrenamiento IA detección/clasificación
│   ├──09_ia_rpf_regression.ipynb                  # Entrenamiento IA de regresión RPF
│   ├──10_agents_validation.ipynb                  # Validación del sistema multi agente 
│   └──11_dynamic_scenarios.ipynb                  # Validación de escenarios dinámicos
├──scripts                                         # Código principal del sistema
│   ├──pipeline
│   │   ├──__init__.py
│   │   ├──build_dataset_ia_real_2022.py           # Pipeline constructor dataset IA 2022
│   │   ├──preprocess_2022_daily_to_monthly.py     # Preprocesado frec diarias -> mensuales
│   │   ├──run_agents.py                           # Orquestador de agentes-> resuls fisico/IA
│   │   └──run_all.py                              # Integración pre agentes (determinista)
│   ├──webapp
│   │   └──app_rpf_dashboard.py                    # Dashboard de visualización
│   ├──__init__.py
│   ├──preprocess.py                               # Preprocesamiento de series de frecuencia
│   ├──event_detection.py                          # Detectores + clasificación
│   ├──hygov_model.py                              # Implementación del modelo HYGOV
│   ├──metrics.py                                  # Cálculo de métricas RPF
│   └──synthesis.py                                # Generación de potencia sintética
├──tests                                           
│   ├──integration                              # Tests de integración
│   │   ├──test_full_rpf_pipeline.py               # Test integración del pipeline RPF
│   │   └──test_run_agents_orchestrator.py         # Valida el orquestador multi agente
│   ├──unit                                        # Tests unitarios
│   │   ├──test_event_detection.py                 # Comprueba el detector de eventos
│   │   ├──test_hygov_model.py                     # Valida la simulación HYGOV
│   │   ├──test_metrics.py                         # Verifica el generador de métricas
│   │   ├──test_pipeline_run_all.py                # Prueba la integración pre agentes
│   │   ├──test_preprocess.py                      # Comprueba el preprocesamiento de señal
│   │   └──test_synthesis.py                       # Verifica generación sintética frec -> pot
│   └──README.md                                # Readme del test
├──main.py                                         # Punto de entrada opcional
├──pytest.ini                                      # framework de pruebas
├──README.md                                    # Este archivo
├──requirements.txt                                # Dependencias
└──.gitignore                                      # Control de versiones mediante Git
```



```
data
├──dataset_ia                                      # datasets de entrenamiento IA
│   ├──events_detection_2022_stats.csv
│   ├──events_detection_2022.csv
│   ├──events_detection_2022.parquet
│   ├──events_rpf_2022_stats.csv
│   ├──events_rpf_2022.csv
│   ├──events_rpf_2022.parquet
│   └──summary_rpf_by_priority_2022.csv
├──processed                                       # datos preprocesados
│   ├──frequency_2022_01_01_02.csv
│   ├──frequency_2022_01_01_02.parquet
│
├──raw                                             # datos crudos
│   ├──2022-01-01.csv
│   ├──2022-01-02.csv
│
├──results                                   # resultados
│   ├──agents                                   # Outputs persistentes del sistema
│   │   ├──summary                                 # Resumen del orquestador de agentes.
│   │   │   ├──detection_agreement_rate.csv
│   │   │   ├──detection_class_distributions.csv
│   │   │   ├──detection_confusion_priority_vs_ia.csv
│   │   │   ├──pipeline_kpis.csv
│   │   │   ├──rpf_ia_errors_by_priority_ia.csv
│   │   │   ├──rpf_ia_errors_by_priority.csv
│   │   │   ├──rpf_ia_errors_global.csv
│   │   │   ├──rpf_physical_metrics_by_priority_ia.csv
│   │   │   ├──rpf_physical_metrics_by_priority.csv
│   │   │   └──rpf_physical_metrics_global.csv
│   │   ├──events_ia.csv
│   │   ├──events_ia.parquet
│   │   ├──metrics_rpf_ia.csv
│   │   ├──metrics_rpf_ia.parquet
│   │   ├──power_hygov.csv
│   │   └──power_hygov.parquet
│   ├──dynamic_scenarios
│   │   └──dynamic_scenarios_summary.csv
│   └──webapp
└──synthetic                                       # datos sintéticos frec -> pot HYGOV
│   ├──freqPot_2022_01_01_02.csv
│   └──freqPot_2022_01_01_02.parquet
```
## Instalación

1. Crear un entorno virtual:

   python -m venv envTFG
   source envTFG/bin/activate        (Linux/macOS)
   envTFG\Scripts\activate           (Windows)

2. Instalar dependencias:

   pip install -r requirements.txt

3. (Opcional) Ejecutar tests:

   pytest tests/unit -q


---

## Ejecución del sistema

### Ejecución completa del pipeline

```bash
python -m scripts.pipeline.run_agents \
  --freq-path data/processed/frequency_2022_01.parquet \
  --output-dir data/results/agents

---

## Genera automáticamente:

   - eventos detectados (físico + IA),
   - métricas RPF (físicas + IA),
   - potencia simulada con HYGOV,
   - resúmenes globales y por categoría.

## Interfaz web interactiva
   - streamlit run scripts/webapp/app_rpf_dashboard.py

Permite:
   - explorar eventos,
   - analizar métricas RPF globales y por clase,
   - comparar métricas físicas vs IA,
   - visualizar frecuencia y potencia por evento.

## Calidad y reproducibilidad

El proyecto incluye:

   - pruebas unitarias para todos los módulos.
   - tests de integración del pipeline completo,
   - validación cruzada de modelos IA,
   - notebooks de verificación física,
   - separación clara de datos y resultados.

## Área temática

El TFG se encuadra en el área de Inteligencia Artificial, aplicando::
   - aprendizaje supervisado,
   - metamodelado físico + IA,
   - análisis automático de sistemas eléctricos,
   - integración IA en sistemas de ingeniería.

## Estado del proyecto

   - Núcleo físico completo y validado.
   - Arquitectura orquestada funcional.
   - Modelos IA entrenados y evaluados.
   - Dashboard operativo.
   - Sistema reproducible y extensible.   

## Referencias principales

- Fingrid (2022). Frequency Quality Report.
- IEEE Power and Energy Society. (2013). Dynamic Models for Turbine-Governors in Power System Studies.
- CAMMESA. Procedimientos RPF del SADI.
- Kundur, P. (1994). Power System Stability and Control.
- Streamlit (2025). A faster way to build and share data apps.

## Contacto

Autor: Cristian Daniel Alonso
TFG – UOC, Grado en Ingeniería Informática, Itinerario de Computación, Area Temática Inteligencia Artificial
e-mail: cdazeus@hotmail.com / calonso7@uoc.edu

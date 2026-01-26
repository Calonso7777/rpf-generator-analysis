# Tests del proyecto - Guía completa

Este directorio contiene **todas las pruebas automáticas** del Trabajo Final de Grado (TFG).  
Su finalidad es garantizar la **correctitud funcional**, la **robustez del sistema multi-agente** y la **reproducibilidad de los resultados** del análisis de Regulación Primaria de Frecuencia (RPF).

Las pruebas están organizadas en **dos niveles complementarios**:  
tests **unitarios** e **integración**, cubriendo desde funciones individuales hasta la ejecución completa del pipeline.


tests
├──integration
│   ├──test_full_rpf_pipeline.py
│   └──test_run_agents_orchestrator.py
├──unit
│   ├──test_event_detection.py
│   ├──test_hygov_model.py
│   ├──test_metrics.py
│   ├──test_pipeline_run_all.py
│   ├──test_preprocess.py
│   └──test_synthesis.py
└──README.md

---

## 1. Tests UNITARIOS (`tests/unit/`)

### Objetivo
- Validar **módulos individuales** de forma aislada.
- Asegurar que cada componente del sistema funciona correctamente **sin depender del resto del pipeline**.
- Detectar errores lógicos, regresiones o inconsistencias en etapas tempranas del desarrollo.

### Alcance
Los tests unitarios verifican funciones y clases clave del sistema, sin ejecutar flujos completos ni generar resultados finales en disco.

### Tests incluidos

#### `test_event_detection.py`
Prueba el **agente de detección de eventos**, incluyendo:
- detección de perturbaciones de frecuencia  
- definición de ventanas temporales (t0, t1)  
- cálculo de severidad (Δf, z-score, max_abs_df)  
- asignación de prioridades físicas (A, B, C)

#### `test_hygov_model.py`
Prueba el **modelo físico HYGOV**, verificando:
- estabilidad numérica del modelo  
- correcta evolución temporal de estados  
- coherencia de la potencia mecánica simulada  
- cumplimiento de límites físicos básicos

#### `test_metrics.py`
Prueba funciones de **cálculo de métricas RPF**, como:
- droop estimado  
- tiempos de respuesta (t10, t50, t90)  
- overshoot  
- manejo de valores faltantes y casos borde

#### `test_pipeline_run_all.py`
Prueba el script `run_all.py` de forma controlada:
- verificación de que el pipeline básico se ejecuta sin errores  
- sin invocar agentes IA ni simulaciones completas  
- enfocado en coherencia estructural

#### `test_preprocess.py`
Prueba el módulo de **preprocesamiento de series de frecuencia**:
- estandarización de columnas  
- remuestreo temporal  
- manejo de outliers  
- generación de timestamps consistentes

#### `test_synthesis.py`
Prueba el módulo de **generación de datos sintéticos**, verificando:
- coherencia temporal  
- rangos físicos razonables  
- compatibilidad con el resto del pipeline

### Características de los tests unitarios
- Rápidos de ejecutar  
- Deterministas  
- No escriben archivos persistentes  
- No dependen de otros módulos  
- Ideales para desarrollo iterativo y depuración  

---

## 2. Tests de INTEGRACIÓN (`tests/integration/`)

### Objetivo
- Validar la **interacción real entre múltiples módulos**.
- Garantizar que el sistema multi-agente funciona correctamente **de extremo a extremo**.
- Detectar errores de integración entre agentes, formatos y flujos de datos.

### Alcance
Los tests de integración ejecutan partes sustanciales (o la totalidad) del pipeline real, utilizando datos de prueba y verificando los resultados generados.

### Tests incluidos

#### `test_full_rpf_pipeline.py`
Ejecuta el **pipeline completo de evaluación RPF**, incluyendo:
- detección de eventos (física + IA)  
- simulación HYGOV  
- cálculo de métricas RPF físicas  
- aplicación de modelos IA de regresión  
- generación de outputs finales  

Verifica que:
- no se producen excepciones  
- se generan archivos Parquet/CSV válidos  
- los DataFrames resultantes contienen las columnas esperadas  

#### `test_run_agents_orchestrator.py`
Prueba específicamente el **orquestador multi-agente (`run_agents.py`)**:
- correcta coordinación entre agentes  
- paso consistente de datos entre etapas  
- generación de resultados en el directorio de salida  
- estabilidad del pipeline ante configuraciones típicas  

### Características de los tests de integración
- Más costosos en tiempo que los unitarios  
- Pueden escribir archivos temporales usando `tmp_path`  
- Trabajan con resultados reales (Parquet / CSV)  
- Simulan escenarios de uso reales del sistema  

---

## 3. Ejecución de los tests

Desde la raíz del proyecto:

```bash
pytest -q

Para ejecutar solo unit tests:

```bash
pytest tests/unit -q

Para ejecutar solo tests de integración:

```bash
pytest tests/integration -q

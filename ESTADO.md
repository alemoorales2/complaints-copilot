# Estado del proyecto

Actualizado el 25 de diciembre de 2026.

## Hecho
- Repo privado en GitHub, con tests y código en Python (`uv`, Polars, scikit-learn).
- Datos: enero-julio de 2026 del archivo oficial del CFPB, 106.108 reclamaciones sin plantillas.
- Referencia: TF-IDF y regresión logística (`alpha=0.25`) para predecir el producto (11 clases).

| En prueba (junio-julio) | Valor |
|---|---|
| Acierto | 81,8 % |
| Macro-F1 | 0,727 |
| Error de calibración (ECE) | 3,0 % |
| Error automatizando el 50 % más seguro | 4,4 % |

- Embeddings (`gte-modernbert-base`) con regresión logística (`alpha=0.1`), comparados en mayo:

| En validación (mayo) | Log-loss | Acierto | Macro-F1 | ECE |
|---|---|---|---|---|
| TF-IDF | 0,581 | 81,7 % | 0,722 | 3,1 % |
| Embeddings | 0,579 | 81,5 % | 0,732 | 1,7 % |
| Media de ambos | 0,542 | 83,3 % | 0,749 | 4,9 % |

Los embeddings solos empatan con TF-IDF; la media de los dos sí mejora con claridad.

- Clasificador elegido: media de ambos, calibrada con temperatura (0,843). Medido en el 16-31 de
  mayo, ajustando la temperatura con el 1-15:

| | Log-loss | Acierto | Macro-F1 | ECE |
|---|---|---|---|---|
| TF-IDF calibrado | 0,571 | 82,1 % | 0,725 | 2,0 % |
| Media calibrada | 0,527 | 83,6 % | 0,748 | 1,8 % |

- Prueba limpia, hecha una sola vez: el método repetido en 2025 (entreno junio-septiembre,
  calibración octubre, prueba noviembre-diciembre). Se confirma la mejora:

| En prueba limpia | Log-loss | Acierto | Macro-F1 | ECE |
|---|---|---|---|---|
| TF-IDF calibrado | 0,595 | 81,2 % | 0,708 | 1,7 % |
| Media calibrada | 0,548 | 82,8 % | 0,731 | 1,4 % |

- Descartado: añadir 2.000-15.000 informes de crédito de 2025 al entrenamiento. Cuantos más, peor
  log-loss en mayo (0,535 sin ninguno; 0,537 en el mejor caso con añadidos).

- Buscador de normativa (`search.py`): BM25 y embeddings, con más peso para las normas propias del
  producto. Cinco normas: Reg E, Reg X, Reg Z, FCRA y FDCPA. Algún artículo necesario sale entre los
  10 primeros en 19 de 21 casos de desarrollo y en 23 de 23 reservados.

## Decisiones
- **Normativa: Reg E, Reg Z, FCRA, FDCPA y Reg X** (hipotecas, el 7 % de las reclamaciones).
- **El producto predicho solo da más peso a unas normas, nunca filtra:** el clasificador falla con
  confianza alta en las categorías pequeñas.
- **Python, sin Rust.** El tiempo se irá en el modelo y en las llamadas al LLM.
- **Azure solo para desplegar.** Hay cuenta Azure for Students; falta iniciar sesión.
- **Reparto por fecha:** entreno enero-abril, validación mayo, prueba junio-julio.
- **El modelo se elige por log-loss en validación,** porque la confianza decide qué se escala.
- **Se adopta la media calibrada.** Mejora a TF-IDF también con los dos calibrados. A cambio, la
  demo tendrá que cargar el modelo de embeddings (298 MB) y PyTorch.

## Pendiente
1. Ampliar la evaluación a 100-200 casos y volver a reservar una parte: la actual ya se ha
   consultado.
2. Detectar cuándo no hay norma aplicable (16 de los 60 casos).
3. Redactar respuestas con citas. Falta elegir proveedor de LLM y presupuesto máximo. Propuesta, sin
   decidir: responder en inglés, como las reclamaciones.
4. API y demo en Azure.

## Ojo con esto
- Las etiquetas de `eval/search_cases.jsonl` las puso Claude y no habrá revisión humana. Las cifras
  del buscador miden el acuerdo con esas etiquetas, no con un experto.
- El clasificador que se usa es `models/classifier.joblib` (`Classifier.load()`). `data/` y `models/`
  no se suben a Git: se regeneran con los comandos del README.
- En la prueba limpia, gestión de deudas baja a F1 0,28 e informes de crédito a 0,54. En gestión de
  deudas, escalar esas predicciones no lo arregla: casi siempre son correctas, pero solo se detecta
  el 17 % de los casos (29 % en mayo). Los demás salen sobre todo como cobro de deudas, un 40 % con
  confianza de 0,8 o más.
- Si cambia el texto de la normativa, sus embeddings se recalculan solos en una carpeta nueva; la
  anterior se puede borrar.
- Gestión de deudas (F1 0,41) y tarjetas prepago (0,43) van mal: tienen pocos ejemplos.
- La media se probó después de ver el empate. Ni ella ni su calibración están evaluadas en
  junio-julio, a propósito.
- La urgencia no viene etiquetada en los datos: hay que definirla.
- Junio-julio de 2026 y noviembre-diciembre de 2025 ya se han consultado. Otra prueba limpia
  exigiría meses anteriores a junio de 2025 y entrenar solo con datos previos a ellos.
- En 2025 los informes de crédito eran el 48 % de los textos y en 2026 son el 2 %: el CFPB casi dejó
  de publicarlos en enero. La prueba limpia los reduce al 2 % para poder comparar.
- Docker y la CLI de Azure no están instalados en el Mac.

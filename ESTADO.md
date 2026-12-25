# Estado del proyecto

Actualizado el 25 de diciembre de 2026.

## Por dónde seguir
**Siguiente paso: medir el flujo completo** (`copilot.py`). Solo se ha probado entero con cuatro
quejas inventadas. No existe todavía un script para medirlo.

- **Con qué:** los 60 casos con `split` "reserva" de `eval/search_cases.jsonl` (38 con norma y 22
  sin ella). El LLM no los ha visto; el buscador y el aviso ya se midieron con ellos, así que esta
  cifra no es del todo limpia. Lo más fiable sería etiquetar 60 reclamaciones nuevas de mayo al azar
  antes de mirar ningún resultado, con el criterio de `evaluate_search.py`.
- **Qué medir:** cuántas salen "lista", "revisar" y "escalar"; en las que no tienen norma, cuántas
  acaban en "lista" (el fallo grave); en las que la tienen, cuántas citan un artículo de `core` y
  cuántas se escalan de más; citas descartadas, coste y segundos.
- **Cómo:** fijar método y criterio de éxito antes de lanzar, y no ajustar nada con lo que salga.
  `compare_llms.py` ya guarda las respuestas, estima el coste y aplica un tope: se puede reutilizar.
- **Coste:** unos 0,40 € del crédito de estudiante para 60 casos. Avisar del coste antes de lanzar.

**Estado del código:** todo está en la rama `buscador-normativa`, sin subir a GitHub ni fusionar con
`main`. Pasan los 67 tests.

```bash
uv run pytest -q
uv run --env-file .env python -m complaints_copilot.copilot "texto de la reclamación, en inglés"
```

Hace falta trabajar en esta misma carpeta: `data/`, `models/` y `.env` no están en Git, así que un
worktree o un clon nuevo no los tiene.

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
  producto. Cinco normas: Reg E, Reg X, Reg Z, FCRA y FDCPA.
- Aviso de que ninguna norma aplica (`coverage.py`), aprendido del motivo que eligió el consumidor.
- Evaluación con 170 casos (`eval/search_cases.jsonl`), 60 de ellos reservados y medidos una vez:

| En la reserva | Valor |
|---|---|
| Algún artículo necesario entre los 5 primeros | 76 % |
| Algún artículo necesario entre los 10 primeros | 84 % |
| Casos sin norma detectados | 77 % (17 de 22) |
| Avisos de más, en casos con norma | 18 % (7 de 38) |

- Comparación de tres LLM en Azure con 30 casos de desarrollo (`answer.py`, `compare_llms.py`), por
  0,94 €. `gpt-5-mini` descartado: solo escala 4 de los 10 casos sin norma. `gpt-5.4-mini` y
  `gpt-5.4` escalan 9 de 10; citan algún artículo necesario en 15 y 18 de 20.
- Flujo completo (`copilot.py`, `Copilot.load().respond(texto)`): clasifica, busca, redacta y
  comprueba las citas. Devuelve "lista", "revisar" o "escalar".

## Decisiones
- **LLM: `gpt-5.4-mini`** (6 € por 1.000 respuestas), que responde en inglés, como las reclamaciones.
- **El aviso de que no hay norma no bloquea:** marca el borrador para revisar. Con las 30 respuestas
  guardadas, bloquear detectaba 10 de 10 casos sin norma en vez de 9, pero escalaba 5 de 20 con
  norma en vez de 3.
- **Normativa: Reg E, Reg Z, FCRA, FDCPA y Reg X** (hipotecas, el 7 % de las reclamaciones).
- **El producto predicho solo da más peso a unas normas, nunca filtra:** el clasificador falla con
  confianza alta en las categorías pequeñas.
- **Python, sin Rust.** El tiempo se irá en el modelo y en las llamadas al LLM.
- **Los LLM también se llaman en Azure,** con el crédito de Azure for Students: 90 € a 25 de
  diciembre de 2026, que caducan el 21 de marzo de 2027. Recurso `complaints-copilot-oai` (grupo
  `complaints-copilot`, Polonia), con `gpt-5-mini`, `gpt-5.4-mini` y `gpt-5.4` desplegados con pago
  por uso.
- **Reparto por fecha:** entreno enero-abril, validación mayo, prueba junio-julio.
- **El modelo se elige por log-loss en validación,** porque la confianza decide qué se escala.
- **Se adopta la media calibrada.** Mejora a TF-IDF también con los dos calibrados. A cambio, la
  demo tendrá que cargar el modelo de embeddings (298 MB) y PyTorch.

## Pendiente
1. Medir el flujo completo (ver «Por dónde seguir»).
2. API y demo en Azure, que debe presentar la respuesta como borrador y no como asesoramiento legal.

## Ojo con esto
- «Lista» solo garantiza que las citas son literales; nadie comprueba si la explicación legal es
  correcta. Al descartar una cita, la frase que se apoyaba en ella sigue en el texto.
- La cuenta de estudiante no deja usar Claude en Azure ni crear un segundo recurso de Azure OpenAI
  en Suecia, donde ya está el de otro proyecto (`fintrack-model`): no tocarlo.
- La clave de Azure va en `.env`, que no se sube a Git.
- `gpt-5.4` tiene un límite de 100.000 tokens por minuto y Azure cuenta también la salida máxima:
  caben unas 10 llamadas por minuto.
- El buscador falla sobre todo con relatos coloquiales, que no se parecen al lenguaje legal: fraudes
  y cargos no autorizados en los que no aparece 12 CFR 1005.11. Dos vías sin probar: que un LLM
  reescriba la consulta en términos legales o reordenar los resultados con otro modelo.
- La reserva de `eval/search_cases.jsonl` ya se ha consultado: si se cambia el buscador o el aviso
  por lo visto en ella, hacen falta casos nuevos para volver a medir.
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
- Gestión de deudas (F1 0,41) y tarjetas prepago (0,43) van mal en TF-IDF: tienen pocos ejemplos.
- La media se probó después de ver el empate. Ni ella ni su calibración están evaluadas en
  junio-julio, a propósito.
- La urgencia no viene etiquetada en los datos: hay que definirla.
- Junio-julio de 2026 y noviembre-diciembre de 2025 ya se han consultado. Otra prueba limpia
  exigiría meses anteriores a junio de 2025 y entrenar solo con datos previos a ellos.
- En 2025 los informes de crédito eran el 48 % de los textos y en 2026 son el 2 %: el CFPB casi dejó
  de publicarlos en enero. La prueba limpia los reduce al 2 % para poder comparar.
- Docker y la CLI de Azure no están instalados en el Mac.

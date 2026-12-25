# Copiloto de reclamaciones bancarias

Sistema que recibe una reclamación bancaria, la clasifica, busca la normativa aplicable y redacta
una respuesta con citas. Cuando no está seguro, la escala a una persona.

**Estado:** fase 3 de 4. El flujo completo funciona en local: clasifica, busca la normativa, redacta
con citas comprobadas y escala cuando toca. Faltan medirlo entero, la API y la demo.

```bash
uv run --env-file .env python -m complaints_copilot.copilot "A debt collector keeps calling after I told them in writing to stop"
```

| Estado | Cuándo |
|---|---|
| Lista | Hay borrador y todas las citas son literales |
| Revisar | Hay borrador, pero se descartó alguna cita o quizá ninguna norma aplica |
| Escalar | Sin borrador: ninguna norma lo resuelve o ninguna cita es literal |

Las citas que no coinciden palabra por palabra con la normativa nunca se muestran. «Lista» no
significa que la explicación sea jurídicamente correcta: eso no se comprueba.

## Resultados de la referencia

TF-IDF y regresión logística para predecir el producto (11 categorías). Se entrena con enero-abril
de 2026, se ajusta con mayo y se evalúa con 23.741 reclamaciones de junio y julio.

| | Acierto | Macro-F1 |
|---|---|---|
| Clase más común | 23,5 % | 0,035 |
| **TF-IDF + regresión logística** | **81,8 %** (IC 95 %: 81,3-82,2) | **0,727** (IC 95 %: 0,717-0,738) |

Si solo se automatizan los casos más seguros y el resto se escala:

| Casos automatizados | Error |
|---|---|
| 50 % | 4,4 % |
| 70 % | 7,8 % |
| 90 % | 13,9 % |
| 100 % | 18,2 % |

- El error de calibración (ECE) es del 3,0 %: la confianza se acerca al acierto real, con margen
  de mejora.
- Funciona bien en hipotecas (F1 0,94) y préstamos de estudios (0,90), y mal en gestión de deudas
  (0,41) y tarjetas prepago (0,43), que son las categorías con menos ejemplos.
- La confusión más frecuente es entre cuentas bancarias y transferencias, que a menudo se solapan.

Todas las cifras están en [reports/baseline.json](reports/baseline.json).

## Embeddings frente a la referencia

Misma regresión logística, pero sobre los embeddings de
[gte-modernbert-base](https://huggingface.co/Alibaba-NLP/gte-modernbert-base). Se compara solo en
mayo (15.251 reclamaciones de validación), sin volver a consultar junio y julio.

| | Log-loss | Acierto | Macro-F1 | ECE | Error al 50 % |
|---|---|---|---|---|---|
| TF-IDF | 0,581 | 81,7 % | 0,722 | 3,1 % | 3,9 % |
| Embeddings | 0,579 | 81,5 % | 0,732 | **1,7 %** | 4,0 % |
| **Media de ambos** | **0,542** | **83,3 %** | **0,749** | 4,9 % | **3,5 %** |

- Los embeddings solos empatan con TF-IDF: la diferencia de log-loss y de acierto no es
  significativa, y la de macro-F1 lo es por muy poco (+0,010; IC 95 %: 0,000-0,019).
- Fallan en casos distintos, así que promediar sus probabilidades sí mejora: +1,6 puntos de acierto
  (IC 95 %: 1,2-2,0) y +0,027 de macro-F1 (IC 95 %: 0,020-0,035).
- La media es demasiado prudente, de ahí su peor ECE: se corrige en el apartado siguiente.
- Los intervalos no incluyen el efecto de haber elegido `alpha` en el mismo mes, y la media se probó
  después de ver que los dos modelos empataban. Falta confirmarlo con meses sin tocar.

Todas las cifras están en [reports/embeddings.json](reports/embeddings.json).

## Clasificador elegido: media calibrada

Se adopta la media de los dos modelos, calibrada con un solo parámetro (temperatura). Para medirla,
la temperatura se ajusta con el 1-15 de mayo y se evalúa con las 8.713 reclamaciones del 16-31:

| | Log-loss | Acierto | Macro-F1 | ECE | Error al 50 % |
|---|---|---|---|---|---|
| TF-IDF calibrado | 0,571 | 82,1 % | 0,725 | 2,0 % | 3,9 % |
| Media sin calibrar | 0,539 | 83,6 % | 0,748 | 5,0 % | 3,6 % |
| **Media calibrada** | **0,527** | **83,6 %** | **0,748** | **1,8 %** | **3,6 %** |

- Con los dos calibrados, la media sigue ganando a TF-IDF: +1,5 puntos de acierto (IC 95 %: 1,1-2,0)
  y +0,023 de macro-F1 (IC 95 %: 0,014-0,031).
- Calibrar no cambia la clase elegida ni reduce apenas el error al automatizar. Sirve para que la
  confianza se pueda leer como probabilidad de acierto y usar como umbral para escalar.
- La temperatura definitiva (0,843) se ajusta con todo mayo.
- Los dos modelos de base se eligieron con ese mismo mes, así que estas cifras pueden ser algo
  optimistas. La prueba limpia lo comprueba con meses sin tocar.

Todas las cifras están en [reports/classifier.json](reports/classifier.json).

## Prueba limpia: el método se confirma

Se repite el método entero en 2025, sin volver a elegir nada: se entrena con junio-septiembre
(80.298 reclamaciones), se calibra con octubre (17.789) y se evalúa una sola vez con las 35.092 de
noviembre y diciembre. El criterio de éxito se fijó antes de ver los resultados.

| | Log-loss | Acierto | Macro-F1 | ECE | Error al 50 % |
|---|---|---|---|---|---|
| TF-IDF calibrado | 0,595 | 81,2 % | 0,708 | 1,7 % | 4,4 % |
| **Media calibrada** | **0,548** | **82,8 %** (IC 95 %: 82,4-83,2) | **0,731** | **1,4 %** | **3,7 %** |

- La mejora es casi idéntica a la de mayo: +1,6 puntos de acierto (IC 95 %: 1,3-1,8) y -0,047 de
  log-loss (IC 95 %: de -0,050 a -0,044).
- Las categorías con pocos ejemplos salen peor que en 2026: gestión de deudas (F1 0,28) e informes
  de crédito (0,54).
- Valida el método, no el modelo que se usará, que está entrenado con 2026.
- Los informes de crédito se reducen al azar al 2,1 % que pesan en 2026. En 2025 eran el 48 % de los
  textos, así que estas cifras no describen la mezcla real de aquel año.
- Los `alpha` se eligieron con mayo de 2026, posterior a esta prueba. Son dos números, y su efecto
  debería ser mínimo.

Todas las cifras están en [reports/clean_test.json](reports/clean_test.json).

## Experimento descartado: más informes de crédito

El clasificador va flojo en informes de crédito (F1 0,65) y solo tiene 1.440 para aprender. Se probó a
añadir al entrenamiento informes de junio-octubre de 2025, tal cual y corrigiendo las probabilidades
a las frecuencias de 2026. Resultados en los días de elección, el 1-15 de mayo:

| Informes añadidos | Log-loss | Log-loss corregido | F1 de informes | F1 corregido |
|---|---|---|---|---|
| **0** | **0,535** | - | 0,63 | - |
| 2.000 | 0,538 | 0,537 | 0,64 | 0,60 |
| 5.000 | 0,546 | 0,539 | 0,58 | 0,54 |
| 15.000 | 0,574 | 0,545 | 0,50 | 0,43 |

Cuantos más se añaden, peor. Se mantiene el clasificador como estaba. El criterio se fijó antes de
ver los resultados; tras una primera pasada se subió el límite de iteraciones, porque dos
entrenamientos no convergían, y la conclusión fue la misma.

Todas las cifras están en [reports/credit_reports.json](reports/credit_reports.json).

## Buscador de normativa

Dada una reclamación, devuelve los artículos aplicables con su cita y su enlace. Cubre cinco normas
federales, 162 artículos en 5.072 fragmentos: Reg E, Reg X y Reg Z (con las interpretaciones
oficiales del CFPB), FCRA y FDCPA.

Combina BM25 y los mismos embeddings del clasificador (`hybrid`), y da más peso a las normas propias
del producto según las probabilidades del clasificador, sin descartar ninguna (`hybrid_laws`).

Se evalúa con 170 reclamaciones de mayo. Con 110 se eligieron los métodos; las otras 60, una muestra
al azar, se reservaron para medirlos una sola vez. Acierta si algún artículo necesario sale entre los
primeros, contando solo los casos en los que alguna norma aplica:

| | Desarrollo (77), top 5 | Desarrollo, top 10 | Reserva (38), top 5 | Reserva, top 10 |
|---|---|---|---|---|
| BM25 | 57 % | 77 % | 53 % | 68 % |
| Embeddings | 81 % | 91 % | 79 % | 82 % |
| Híbrido | 75 % | 91 % | 66 % | 79 % |
| **Híbrido con peso por norma** | **83 %** | **97 %** | **76 %** | **84 %** (IC 95 %: 74-95) |

- La primera evaluación, con 23 casos más cortos y equilibrados por producto, daba un 100 % en el
  top 10. Esta es más realista y la sustituye.
- Con 38 casos no se puede asegurar que el método elegido sea mejor que los embeddings solos.
- Entre los 10 primeros están, de media, el 83 % de los artículos necesarios.
- **Las etiquetas las puso Claude**, leyendo solo la reclamación, y no las ha revisado nadie. Las
  cifras miden el acuerdo con esas etiquetas, no con un experto. La tabla de normas por producto y las
  reglas del aviso también son suyas.
- Los casos tienen entre 100 y 3.000 caracteres, como el 89 % de las reclamaciones de mayo.

### Aviso de que ninguna norma aplica

En 22 de los 60 casos de la reserva ninguna de las cinco normas resuelve el problema: cierres de
cuenta, fondos retenidos, promociones o contratos. El buscador devuelve artículos igualmente, así que
un segundo modelo avisa para que lo vea una persona.

Como hay pocos casos etiquetados, aprende del motivo que eligió cada consumidor en 54.450 reclamaciones
de enero-abril: unos motivos casi nunca tienen norma y otros casi siempre. Al predecir solo usa el texto.

| | Desarrollo | Reserva |
|---|---|---|
| Casos sin norma que detecta | 85 % | 77 % (IC 95 %: 58-94) |
| Avisos de más, en casos con norma | 9 % | 18 % (IC 95 %: 7-31) |
| AUC | 0,90 | 0,86 (IC 95 %: 0,76-0,94) |

- En desarrollo superó a medir el parecido con la normativa (AUC 0,75) y a aprender solo de los casos
  etiquetados (0,78).
- Se le escapan los casos que hablan de un tema cubierto pero quedan fuera por un detalle, como una
  cuenta de empresa, que Reg E no protege.
- Avisa en el 34 % de las reclamaciones de mayo.

Los casos están en [eval/search_cases.jsonl](eval/search_cases.jsonl) y las cifras en
[reports/search.json](reports/search.json). Para probarlo:

```bash
uv run python -m complaints_copilot.search "A debt collector keeps texting me after I asked them in writing to stop"
```

## Qué LLM redacta mejor

Tres modelos de OpenAI en Azure responden a las mismas 30 reclamaciones de desarrollo (20 con norma
aplicable y 10 sin ella), con los 10 artículos que encuentra el buscador. Solo pueden citar esos, y
un control sin LLM comprueba que cada cita sea literal.

| | gpt-5-mini | **gpt-5.4-mini** | gpt-5.4 |
|---|---|---|---|
| Cita algún artículo necesario | 18 de 20 | **15 de 20** | 18 de 20 |
| Escala cuando ninguna norma aplica | 4 de 10 | **9 de 10** | 9 de 10 |
| Escala de más, habiendo norma | 1 de 20 | **3 de 20** | 1 de 20 |
| Citas literales | 70 % | **96 %** | 95 % |
| Coste de 1.000 respuestas | 3 € | **6 €** | 22 € |
| Segundos por respuesta (mediana) | 7 | **3** | 8 |

- `gpt-5-mini` queda descartado: casi siempre busca una norma que citar aunque no la haya, y recorta
  las citas.
- Entre los otros dos se recomienda `gpt-5.4-mini`, según el criterio fijado antes de la prueba: el
  más barato que no invente citas y acierte casi tanto como el mejor. Con 20 casos, 15 frente a 18 no
  es una diferencia concluyente. `gpt-5.4` matiza mejor cuando pueden aplicarse dos normas.
- Casi todas las citas no literales omiten o reordenan palabras del artículo. Aun así, no deben
  llegar al usuario: el control permite descartarlas.
- No se mide si la explicación es jurídicamente correcta.

Las cifras están en [reports/llms.json](reports/llms.json). Para repetirlo hace falta un recurso de
Azure OpenAI con los tres modelos y un `.env` con `AZURE_OPENAI_ENDPOINT` y `AZURE_OPENAI_API_KEY`.
Costó 0,94 €:

```bash
uv run python -m complaints_copilot.compare_llms
uv run --env-file .env python -m complaints_copilot.compare_llms --run
```

La primera orden solo estima el coste; la segunda llama a los modelos.

## Datos

La normativa viene de [eCFR](https://www.ecfr.gov/), a 22 de diciembre de 2026, y del
[U.S. Code](https://uscode.house.gov/), vigente a 17 de diciembre de 2026 (salvo la ley 119-155, que
la fuente aún no incorpora). Quedan fuera los apéndices, casi todos formularios modelo. Los enlaces
de FCRA y FDCPA llevan a la edición anual de GovInfo, que puede ir por detrás del texto usado.

Los textos de las reclamaciones vienen del [archivo oficial del CFPB](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/),
el regulador financiero de consumo de EE. UU. El CFPB
[dejó de publicar los textos](https://www.consumerfinancemonitor.com/2026/08/18/cfpb-ends-publication-of-consumer-complaint-narratives-and-data-visualizations/)
en agosto de 2026, pero mantiene los ya publicados.

De 121.394 reclamaciones con texto quedan 106.108 tras quitar plantillas copiadas. Una de ellas
aparecía 1.744 veces, y repetirla en entrenamiento y prueba habría inflado el resultado.

## Limitaciones

- **No es asesoramiento legal,** y faltan normas que aparecen en las reclamaciones, como Reg CC
  (disponibilidad de fondos), Reg DD (cuentas de ahorro), Reg F y Reg V, que desarrollan FDCPA y
  FCRA, y las leyes estatales.
- **Sesgo de selección:** los informes de crédito son el 91 % de las reclamaciones de la muestra,
  pero solo el 0,1 % de ellas trae texto. El modelo no representa el volumen real.
- **Etiquetas con ruido:** el producto lo elige el consumidor, no un experto.
- **Relatos no verificados:** son la versión de una de las partes.
- **Junio-julio de 2026 se consultó más de una vez:** se miró al comparar criterios para elegir la
  regularización. Por eso el método se confirmó aparte, con meses de 2025 que no se habían tocado.

## Cómo reproducirlo

Requiere [uv](https://docs.astral.sh/uv/). Descarga unos 150 MB de datos, y otros 290 MB para la
prueba limpia.

```bash
uv sync
uv run python -m complaints_copilot.download
uv run python -m complaints_copilot.data
uv run python -m complaints_copilot.baseline
uv run python -m complaints_copilot.embeddings
uv run python -m complaints_copilot.compare
uv run python -m complaints_copilot.classifier
uv run python -m complaints_copilot.clean_test
uv run python -m complaints_copilot.credit_reports
uv run python -m complaints_copilot.regulations
uv run python -m complaints_copilot.coverage
uv run python -m complaints_copilot.evaluate_search
uv run pytest
```

El paso de embeddings descarga 298 MB y tarda unos 25 minutos en un Mac con chip M5; la prueba limpia
calcula los suyos y tarda más. Si se cortan, al repetirlos continúan por donde iban.

## Próximas fases

1. ~~Datos y clasificador de referencia~~
2. ~~Clasificador con embeddings, combinado con la referencia y calibrado~~
3. Búsqueda de normativa, aviso de que no hay y respuestas con citas (hechos); falta evaluar el
   conjunto
4. API y demo desplegadas en Azure

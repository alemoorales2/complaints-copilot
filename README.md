# Copiloto de reclamaciones bancarias

Sistema que recibe una reclamación bancaria, la clasifica, busca la normativa aplicable y redacta
una respuesta con citas. Cuando no está seguro, la escala a una persona.

**Estado:** fase 1 de 4. Hay datos limpios y un clasificador de referencia; aún no hay RAG ni LLM.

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

## Datos

Los textos vienen del [archivo oficial del CFPB](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/),
el regulador financiero de consumo de EE. UU. El CFPB
[dejó de publicar los textos](https://www.consumerfinancemonitor.com/2026/08/18/cfpb-ends-publication-of-consumer-complaint-narratives-and-data-visualizations/)
en agosto de 2026, pero mantiene los ya publicados.

De 121.394 reclamaciones con texto quedan 106.108 tras quitar plantillas copiadas. Una de ellas
aparecía 1.724 veces, y repetirla en entrenamiento y prueba habría inflado el resultado.

## Limitaciones

- **Sesgo de selección:** los informes de crédito son el 91 % de las reclamaciones de la muestra,
  pero solo el 0,1 % de ellas trae texto. El modelo no representa el volumen real.
- **Etiquetas con ruido:** el producto lo elige el consumidor, no un experto.
- **Relatos no verificados:** son la versión de una de las partes.
- **Conjunto de prueba consultado más de una vez:** se miró al comparar criterios para elegir la
  regularización. El modelo final se elige solo con validación, pero la prueba no es del todo
  virgen. La evaluación final usará meses que no se han tocado.

## Cómo reproducirlo

Requiere [uv](https://docs.astral.sh/uv/). Descarga unos 150 MB.

```bash
uv sync
uv run python -m complaints_copilot.download
uv run python -m complaints_copilot.data
uv run python -m complaints_copilot.baseline
uv run pytest
```

## Próximas fases

1. ~~Datos y clasificador de referencia~~
2. Clasificador con embeddings, para ver si supera a la referencia
3. Búsqueda de normativa y respuestas con citas, evaluadas por separado
4. API y demo desplegadas en Azure

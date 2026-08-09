<div align="center">

# 🤖 GPT desde cero

### Implementación educativa y notas de estudio en español para comprender cómo se construye un GPT paso a paso

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Language%20Models-purple)
![License](https://img.shields.io/badge/License-Apache%202.0-green)

</div>

## Objetivo

El objetivo es comprender el pipeline completo construyéndolo paso a paso:

```text
texto → tokenización → embeddings → attention → Transformer
      → GPT → pretraining → classification fine-tuning
```

## Contenido

| Notebook | Tema |
|---|---|
| 01 | Procesamiento de texto, tokenización y embeddings |
| 02 | Self-attention, causal attention y multi-head attention |
| 03 | LayerNorm, GELU, FeedForward, TransformerBlock y GPT |
| 04 | Loss, pretraining, decoding y checkpoints |
| 05 | Fine-tuning para clasificación de spam |

## Filosofía educativa

Los notebooks siguen la progresión problema → intuición → ejemplo → implementación → shapes → resultado → interpretación. Algunas implementaciones se repiten intencionalmente para mantener cada notebook autocontenido y ejecutable con **Restart Kernel → Run All**.

## Estructura

```text
.
├── notebooks/             # notebooks educativos paso a paso
├── src/                   # código final reutilizable del modelo
├── tests/                 # pruebas para validar funciones y componentes
├── data/                  # datos utilizados en los notebooks
├── ATTRIBUTION.md         # atribución a Sebastian Raschka
├── environment.yml        # entorno Conda del proyecto
├── LICENSE                # licencia del repositorio
├── pyproject.toml         # configuración y dependencias del proyecto
├── README.md              # descripción general del repositorio
└── .gitignore             # archivos que Git no debe subir
```

La duplicación entre `notebooks/` y `src/` es deliberada: los primeros enseñan la progresión y el segundo ofrece solo los componentes finales reutilizables.

## Instalación

Con Conda:

```bash
conda env create -f environment.yml
conda activate gpt-desde-cero
jupyter lab
```

Con `venv` y pip:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
jupyter lab
```

En Windows, la activación equivalente es `.venv\Scripts\activate`.

## Cómo estudiar el repositorio

Se recomienda recorrer 01 → 02 → 03 → 04 → 05. Cada notebook es autocontenido, aunque la secuencia construye un hilo conceptual desde el texto hasta el fine-tuning.

## Recursos computacionales

Las rutas principales usan configuraciones pequeñas pensadas para demostraciones en CPU. GPT-2 124M queda como opción explícita y desactivada; los resultados de los modelos pequeños ilustran el proceso, no la calidad de un LLM completo.

## Datos y checkpoints

`data/the-verdict.txt` forma parte de los ejemplos. El notebook 05 puede descargar el SMS Spam Collection y generar sus particiones localmente; consulta [`data/README.md`](data/README.md).

El notebook 04 puede crear `checkpoints/gpt_demo_weights.pth`, que el 05 reutiliza cuando existe. Si falta, el 05 utiliza su fallback educativo. Otros artefactos posibles son `gpt_demo_training.pth`, `spam_classifier_demo.pth` y el GPT-2 124M opcional. Ninguno se versiona.

## Tests

```bash
pytest -q
```

Los tests usan configuraciones pequeñas, CPU y archivos temporales; no descargan modelos ni datasets.

## Atribución

El recorrido se basa en Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, y en [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch). Este proyecto no es oficial ni afiliado. Consulta [`ATTRIBUTION.md`](ATTRIBUTION.md) para los detalles y la cita bibliográfica.

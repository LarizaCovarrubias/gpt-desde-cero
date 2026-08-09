<div align="center">

# 🤖 GPT desde cero

### Implementación educativa y notas de estudio para comprender cómo se construye un GPT paso a paso

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Language%20Models-purple)
![License](https://img.shields.io/badge/License-Apache%202.0-green)

</div>

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>Descripción</h3>
      <p>
        Este repositorio reúne notebooks y componentes en Python orientados al estudio práctico de la arquitectura GPT. El contenido combina explicación conceptual, implementación y experimentación con configuraciones pequeñas y reproducibles.
      </p>
    </td>
    <td width="50%" valign="top">
      <h3>Objetivo</h3>
      <p>
        Construir y analizar un GPT desde sus componentes fundamentales hasta su adaptación a una tarea de clasificación.
      </p>
    </td>
  </tr>
</table>
<tr>


## Contenido

Los notebooks siguen la progresión: **problema → intuición → ejemplo → implementación → shapes → resultado → interpretación**

<div align="center">

<table>
  <thead>
    <tr>
      <th>Notebook</th>
      <th>Tema</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>01</td>
      <td>Procesamiento de texto, tokenización y embeddings</td>
    </tr>
    <tr>
      <td>02</td>
      <td>Self-attention, causal attention y multi-head attention</td>
    </tr>
    <tr>
      <td>03</td>
      <td>LayerNorm, GELU, FeedForward, TransformerBlock y GPT</td>
    </tr>
    <tr>
      <td>04</td>
      <td>Loss, pretraining, generación de texto y checkpoints</td>
    </tr>
    <tr>
      <td>05</td>
      <td>Fine-tuning para clasificación de spam</td>
    </tr>
  </tbody>
</table>

</div>

Algunas implementaciones se repiten intencionalmente para mantener cada notebook autocontenido y ejecutable con **Restart Kernel → Run All**.

## Estructura

```text
.
├── notebooks/             # notebooks educativos paso a paso
├── src/                   # código final reutilizable del modelo
├── tests/                 # pruebas para validar funciones y componentes
├── data/                  # datos utilizados en los notebooks
├── ATTRIBUTION.md         # fuentes y atribución
├── environment.yml        # entorno Conda
├── LICENSE                # licencia del repositorio
├── pyproject.toml         # configuración y dependencias
└── README.md              # documentación principal
```

La duplicación entre `notebooks/` y `src/` es deliberada: los notebooks muestran el proceso de construcción, mientras que `src/` concentra los componentes finales reutilizables.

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

En Windows:

```text
.venv\Scripts\activate
```

## Cómo estudiar el repositorio

Se recomienda recorrer los notebooks en orden: **01 → 02 → 03 → 04 → 05**

La secuencia avanza desde la representación del texto hasta el entrenamiento y adaptación del modelo para una tarea de clasificación.

## Recursos computacionales

Las ejecuciones principales utilizan configuraciones pequeñas pensadas para CPU. GPT-2 124M se mantiene como una opción adicional y desactivada por defecto.

Los modelos reducidos permiten estudiar el funcionamiento del pipeline sin pretender reproducir el rendimiento de un LLM completo.

## Datos y checkpoints

`data/the-verdict.txt` se utiliza en los ejemplos del proyecto.

El notebook 05 puede descargar el **SMS Spam Collection** y generar localmente las particiones necesarias. Consulta `data/README.md` para más información.

El notebook 04 puede generar `checkpoints/gpt_demo_weights.pth`, que el notebook 05 reutiliza cuando está disponible. También pueden crearse archivos como `gpt_demo_training.pth` y `spam_classifier_demo.pth`.

Estos artefactos se generan durante la ejecución y no forman parte del repositorio.

## Tests

Para ejecutar las pruebas:

```bash
pytest -q
```

Los tests utilizan configuraciones pequeñas, CPU y archivos temporales; no requieren descargar modelos ni datasets externos.

## Atribución

El contenido toma como referencia *Build a Large Language Model (From Scratch)* de Sebastian Raschka, publicado por Manning, y el repositorio oficial [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch).

Este proyecto no es oficial ni está afiliado con Sebastian Raschka o Manning. Consulta [`ATTRIBUTION.md`](ATTRIBUTION.md) para los detalles y la referencia bibliográfica.

## Licencia

El código de este repositorio se distribuye bajo la **Apache License 2.0**. Consulta [`LICENSE`](LICENSE) para conocer los términos completos.

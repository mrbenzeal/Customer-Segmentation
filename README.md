# Mall Customer Segmentation Using Unsupervised Learning

![Python](https://img.shields.io/badge/Python-ML-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-App-red) ![License](https://img.shields.io/badge/License-MIT-green)

**Author:** Obinna Ani · [@mrbenzeal](https://github.com/mrbenzeal)  
**Programme:** Tech4Youth AI & Machine Learning — TechQuest STEM Academy  
**Category:** Clustering

[Application demo](https://customer-segmentation-by-mrbenzeal.streamlit.app) · [Training code](https://github.com/mrbenzeal/Customer-Segmentation/blob/main/train.py) · [Evaluation evidence](https://github.com/mrbenzeal/Customer-Segmentation/blob/main/artifacts/metrics.json)

## Project overview

An unsupervised learning application grouping mall shoppers by age, annual income and spending score.

## Business problem

Uniform marketing strategies can overlook meaningful differences in shopping behaviour. Grouping customers by observable attributes can inform more relevant marketing experiments.

## Objectives

- Identify customer groups.
- Compare clustering methods.
- Choose a suitable cluster count.
- Visualize and interpret segment profiles..

## Dataset and features

- Source: [Mall Customers](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
- Records used: 200
- Inputs: Age, annual income in thousands of dollars and spending score (1–100).
- Target: No labelled target.

## Technology stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Joblib, Jupyter Notebook, Streamlit and GitHub.

## Methodology

Standardize the three inputs; examine inertia and silhouette scores for k=2–10; select six clusters using silhouette scores; compare K-Means with agglomerative clustering; project standardized features onto two principal components and summarize segment averages.

The training script generates reusable model artifacts and evaluation evidence. The Streamlit interface loads the saved model for interactive inference.

## Model comparison and results

| Model | Silhouette score | Clusters |
| --- | --- | --- |
| K-Means | 0.4274 | 6 |
| Agglomerative Clustering | 0.4201 | 6 |

**Selected model:** K-Means (k=6).

The six groups contain 33, 45, 24, 39, 38 and 21 shoppers respectively (cluster IDs 0–5). The first two principal components explain 77.57% of standardized feature variance. Silhouette indicates moderate separation, not classification accuracy.

Results are from the repository's [saved evaluation report](artifacts/metrics.json). For supervised models, the holdout was also used to compare candidates; an independent final test or cross-validation would provide stronger evidence.

## Visualization

![Project analysis](artifacts/pca_segments.png)

## Application demonstration

[Open Streamlit application](https://customer-segmentation-by-mrbenzeal.streamlit.app). Enter age, annual income and spending score to review the assigned customer segment.

The URL is listed in the original repository; I checked public access before sharing.

## Repository structure

```text
Customer-Segmentation/
├── analysis.ipynb       # Exploratory analysis and workflow
├── train.py             # Preprocessing, model fitting and evaluation
├── streamlit_app.py     # Interactive application
├── requirements.txt     # Python dependencies
├── artifacts/           # Saved model, metrics and figures
├── data/                # Downloaded mall customers dataset
├── README.md            # Project documentation
└── LICENSE              # MIT license
```

## Run locally

```bash
git clone https://github.com/mrbenzeal/Customer-Segmentation.git
cd Customer-Segmentation
python -m venv .venv
```

Activate the environment (Windows PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

On macOS/Linux use `source .venv/bin/activate`. Then:

```bash
python -m pip install -r requirements.txt
python train.py
py -m streamlit run streamlit_app.py
```

Open `analysis.ipynb` in Jupyter to explore the workflow. If dataset retrieval fails, consult the dataset source and training script for the expected file location. Only load trusted Joblib artifacts.

## Deployment

In Streamlit Community Cloud, select this repository, the `main` branch and `streamlit_app.py`. Ensure dependencies and generated model artifacts are present. Verify public permissions and test a sample input.

## Limitations and responsible use

Small sample, no ground-truth labels and subjective cluster descriptions limit generalization. Segments are not fixed personal identities.

## Future improvements

Validate cluster stability on larger datasets, test alternative algorithms and evaluate business outcomes before targeting customers.

###  :movie_camera: Video Demo
- After a brief introduction, let's dive a little deeper into the project.
- Here is the walkthrough of the Mall Customer Segmentation project.

![Video Demo](Customer%20Segmentation%20Demonstration%20Video/Customer%20Segmentation%20Demonstration%20Video.mp4)

<html><body><div><video src="https://github.com/mrbenzeal/Customer-Segmentation/blob/main/Customer%20Segmentation%20Demonstration%20Video/Customer%20Segmentation%20Demonstration%20Video.mp4"  autoplay loop controls width="500"></video></div></body></html>

<p align="center">Video Demonstration</p>

## Author and license

I am **Obinna Ani**, an aspiring AI/ML practitioner seeking internship opportunities to apply and strengthen my skills in data analysis, model development and practical AI solutions.

GitHub: [mrbenzeal](https://github.com/mrbenzeal). 
Code is licensed under the [MIT License](LICENSE); dataset terms are separate.

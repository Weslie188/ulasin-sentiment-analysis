# Ulas.in: Restaurant Review Sentiment Analysis

The data science part of Ulas.in, a tool that turns customer reviews into advice for small restaurants in Indonesia. This notebook explores the reviews, prepares the text, and evaluates a fine-tuned IndoBERT model with three classes: negative, neutral, and positive.

Ulas.in is a team project at Universitas Bunda Mulia by Clement Wibowo Widhianto, Weslie Austin, and Paskalis Peter. The web app (Next.js, FastAPI, and an LLM agent) lives in Clement's repository: **[Clementcww/Ulas.in](https://github.com/Clementcww/Ulas.in)**.

## Architecture

```mermaid
flowchart LR
  A[Google Maps and PergiKuliner reviews] --> B[Remove duplicates]
  B --> C[Lowercase, remove symbols, normalize slang]
  C --> D[Fine-tuned IndoBERT]
  D --> E[Negative / Neutral / Positive]
  E --> F[LLM agent in the web app]
  F --> G[Summary and advice for the owner]
```

## Results

The team's paper reports 89.90% accuracy and a weighted F1 of 0.885. Most reviews are positive, so this notebook also tests the model on a balanced sample of 1,286 unique reviews:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.85 | 0.73 | 0.79 |
| Neutral | 0.78 | 0.12 | 0.21 |
| Positive | 0.52 | 1.00 | 0.68 |
| **Accuracy** | | | **0.60** |

The model finds complaints well but labels most neutral reviews as positive. The sample may overlap with the training data, so a separate test set and better balancing for the neutral class come next.

## Run

```bash
pip install -r requirements.txt
jupyter lab sentiment_analysis.ipynb
```

The reviews and model weights are not included. Save your own reviews as `Dataset_1.csv` with the columns `Rating, Review, Sentiment`, put the model in `model/model_sentimen_final` (see the app repository), and set `RECOMPUTE = True`. The notebook text is in Indonesian, and its outputs are cleared.

📚 Moujiz — Scientific Paper Summarization & Auto-Tagging

Moujiz is an AI-powered application designed to automatically summarize scientific research papers and generate topic tags based on their content. The project integrates abstractive summarization and multi-label classification models to assist researchers in quickly understanding lengthy academic papers.

🚀 Project Overview

This repository contains the full implementation of the Moujiz system, including:

- A summarization pipeline using BigBird-Pegasus-Large for long-document summarization.

- An auto-tagging model built on BERT for multi-label classification of research abstracts.

- A baseline TF-IDF summarization module for explainability and benchmarking.

The app processes uploaded research papers, extracts key sentences, generates summaries, and automatically assigns category tags relevant to the paper’s subject area.

🧩 Core Components
1. Text Summarization (BigBird-Pegasus)

- Utilizes the google/bigbird-pegasus-large-arxiv model from Hugging Face.

- Supports long input sequences (up to 4,096 tokens).

- Generates human-readable summaries through token decoding.

- Evaluated using ROUGE, Precision, Recall, and Accuracy metrics.

2. Auto-Tagging (Multi-Label Classification with BERT)

- Fine-tunes a pre-trained BERT model for multi-label category prediction.

- Implements tokenization, attention masks, and thresholding to assign multiple tags.

- Evaluated using Precision@k, Recall@k, F1-score, and Hamming Loss.

3. TF-IDF Baseline Summarizer

- Uses sentence scoring based on word importance.

- Extracts top-ranked sentences to form an extractive summary.

- Serves as a performance benchmark against transformer-based models.

⚙️ Tech Stack

- Python 3.10+

- PyTorch

- Transformers (Hugging Face)

- Scikit-learn

- Pandas / NumPy

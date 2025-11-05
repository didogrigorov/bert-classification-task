# Scientific Text Classification with BERT

This repository presents a complete workflow for multi-class classification of scientific articles, such as arXiv abstracts, using Transformer-based language models.  
The notebook fine-tunes the pretrained `bert-base-cased` model through the Hugging Face Transformers library to automatically predict the primary research category of each paper based on its title and abstract.  
Two models were tested with distinct hyperparameter configurations to evaluate the effect of learning rate, batch size, and training stability on model generalization.

---

## Project Overview

Scientific repositories like [arXiv](https://arxiv.org/) receive thousands of submissions daily across multiple research fields.  
Automating the categorization process is crucial for scalable search, indexing, and recommendation systems.  
Traditional statistical methods (e.g., TF-IDF + SVM) are limited in handling the complex semantics and specialized vocabulary found in scientific text.  
Modern Transformer models, particularly BERT, enable contextual understanding across long sequences and can effectively distinguish related research areas.

This project demonstrates:

- End-to-end text classification using BERT and the Hugging Face Transformers API.  
- Extensive Exploratory Data Analysis (EDA) and text preprocessing for scientific abstracts.  
- Comparative evaluation of two model configurations.  
- Comprehensive performance assessment using accuracy, precision, recall, and F1 scores.  
- Error analysis via confusion matrices and per-class reports.

---

## Literature Foundation

### 1. [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding — Devlin et al., 2019](https://arxiv.org/abs/1810.04805)
Introduced the BERT architecture and the concept of fine-tuning pretrained language models on downstream tasks.  
This project follows the same principle by attaching a classification layer to the BERT encoder and training it end-to-end on labeled arXiv abstracts.

### 2. [Transformers: State-of-the-Art Natural Language Processing — Wolf et al., 2020 (ACL Anthology)](https://aclanthology.org/2020.emnlp-demos.6/)  
[arXiv mirror](https://arxiv.org/abs/1910.03771)
Describes the Hugging Face Transformers library, which provides the unified interfaces (`AutoTokenizer`, `AutoModelForSequenceClassification`, `Trainer`, `TrainingArguments`) used in this implementation.

### 3. [How to Fine-Tune BERT for Text Classification? — Sun et al., 2019](https://arxiv.org/abs/1905.05583)
Systematically analyzes the impact of learning rate, batch size, sequence length, and training epochs on fine-tuning performance.  
This study guided the experimental setup used here.

### 4. [SciBERT: A Pretrained Language Model for Scientific Text — Beltagy et al., 2019](https://arxiv.org/abs/1903.10676)
Introduces SciBERT, a domain-specific variant of BERT trained on scientific corpora.  
While not implemented in this project, SciBERT represents a strong future baseline for this task.

---

## Dataset, EDA, and Preprocessing

### Data Source
The dataset consists of arXiv metadata containing paper titles, abstracts, and category labels.  
Each entry corresponds to a single paper and is tagged with one or more subject categories.

### Sampling and Structure
- The full dataset exceeds one million records.  
- For feasibility, a random subset of 300,000 records was sampled.  
- Only three columns were retained: `title`, `abstract`, and `categories`.

### Text Cleaning
- Removal of URLs, LaTeX equations, and extra whitespace.  
- Titles and abstracts combined into a single `content` field.  
- Non-string entries replaced with empty strings.  
- Duplicate entries and missing abstracts removed.

### Exploratory Data Analysis
EDA examined:
- **Distribution of text lengths** (titles, abstracts).  
- **Frequency of categories** and rare labels.  
- **Imbalance ratios** between dominant and rare categories.  
- **Word count statistics**: average, 90th percentile, and tail distributions.  

These analyses informed preprocessing decisions:
- Set `MAX_LENGTH = 384` based on token length distribution.  
- Removed rare categories with fewer than 2,000 samples.  
- Applied upsampling to balance class representation before training.

### Data Balancing
- Implemented stratified sampling to preserve label proportions.  
- Applied controlled upsampling using `groupby(...).apply(lambda x: x.sample(..., replace=True))`.  
- Produced a balanced dataset with 2,000 samples per class for training and evaluation.

---

## Model Configuration and Experiments

Two experiments were conducted:

### Model 1: Baseline Configuration
- **Batch size:** 128  
- **Learning rate:** 2e-5  
- **Epochs:** 3  
- **Scheduler:** Linear warmup  
- **Evaluation:** Every 200 steps  
- **Early stopping patience:** 1  

Result: Fast convergence, higher early accuracy (~50%), but mild overfitting signs.

### Model 2: Optimized Configuration
- **Batch size:** 16  
- **Learning rate:** 1e-5  
- **Epochs:** 4  
- **Scheduler:** Cosine decay with warmup ratio 0.1  
- **FP16 precision:** Enabled  
- **Gradient accumulation:** 2 steps  
- **Early stopping patience:** 10  

Result: Smoother convergence, reduced loss gap, improved generalization, and more balanced per-class performance.  
The macro-F1 score grew steadily, indicating stronger representation of minority categories.

---

## Metrics Selection and Interpretation

### Rationale for Metric Choice

Because the dataset is **imbalanced** and includes **many categories (145 total)**, accuracy alone is insufficient.  
Instead, F1-based measures were used to capture both precision and recall dynamics.

| Metric | Description | Interpretation |
|--------|--------------|----------------|
| **Accuracy** | Overall proportion of correct predictions. | Measures global correctness but can hide imbalance. |
| **Micro-F1** | Aggregates all TP/FP/FN counts globally. | Reflects the model’s overall ability to classify correctly across all samples. |
| **Macro-F1** | Average of F1 across all classes. | Key metric; treats all categories equally regardless of frequency. |
| **Weighted-F1** | Weighted average by class support. | Provides realistic overall score accounting for class distribution. |

### Why Macro-F1 Is Key
Macro-F1 ensures **equal importance** for rare categories (e.g., niche physics or mathematics subfields).  
A strong Macro-F1 score indicates that the classifier performs fairly across all research areas, not just dominant ones.

### Observed Performance Trends
- Accuracy and micro-F1 increased consistently through training, reflecting stable optimization.  
- Macro-F1 grew more gradually, highlighting progressive improvement in rare-category recognition.  
- Weighted-F1 remained slightly higher than macro-F1, indicating reliable performance on frequent classes with gradual balancing on rare ones.

---

## Evaluation and Results

### Key Findings
- **Loss curves:** Training and validation losses decreased smoothly, showing effective learning without overfitting.  
- **Accuracy:** Improved steadily across training steps, with slower but more reliable growth in the optimized model.  
- **Macro-F1:** Reached approximately 0.45–0.46 in the best epoch, representing strong overall balance.  
- **Category fairness:** Narrow gap between macro and weighted F1 implies well-distributed performance.  

### Confusion Matrix Insights
Misclassifications mostly occur between semantically close fields:
- `cond-mat.other` ↔ `cond-mat.quant-gas`
- `astro-ph` ↔ `astro-ph.CO`
- `stat.ML` ↔ `cs.LG`
- `hep-th` ↔ `gr-qc`
- `math.CO` ↔ `cs.DM`

These are conceptually overlapping categories, confirming that the model learns true semantic proximity rather than random misassignments.

---

## Metrics Summary (Best Model)

| Metric | Value (approx.) | Comment |
|--------|-----------------|----------|
| **Accuracy** | 0.50 | Moderate absolute accuracy for 145 classes. |
| **Micro-F1** | 0.49 | Strong alignment with overall accuracy. |
| **Macro-F1** | 0.46 | Key indicator of balanced performance. |
| **Weighted-F1** | 0.48 | Suggests consistent performance on frequent labels. |

---

## Technical Setup

| Parameter | Value |
|------------|--------|
| Base Model | `bert-base-cased` |
| Tokenizer | `AutoTokenizer` |
| Framework | Hugging Face Transformers |
| Optimizer | AdamW (fused) |
| Learning Rate Scheduler | Cosine decay with warmup |
| Max Sequence Length | 384 |
| Precision | FP16 |
| Training Platform | Google Colab / PyTorch |
| Dataset Split | 80% train / 10% validation / 10% test (stratified) |

## Conclusion

This project demonstrates the effectiveness of transformer-based models for large-scale scientific text classification, using arXiv abstracts as a representative dataset.  
Through careful preprocessing, data balancing, and systematic experimentation with hyperparameters, the BERT architecture proved capable of capturing fine-grained semantic differences between research fields.

Two configurations of the same model were compared.  
The first, with a larger batch size and higher learning rate, converged quickly but showed minor overfitting and class imbalance bias.  
The second, optimized with a smaller learning rate, cosine learning-rate scheduling, and mixed-precision training, achieved smoother convergence, stronger generalization, and fairer performance across all scientific categories.  

Evaluation metrics confirmed that **macro-F1** is the most appropriate indicator for multi-class scientific classification, as it equally values performance across dominant and rare research domains.  
The optimized model achieved consistent improvements in macro-F1 and reduced the disparity between macro and weighted averages, reflecting better balance across classes.

Error analysis revealed that most misclassifications occurred between **closely related subfields**, such as condensed matter and quantum gases or astrophysics and cosmology.  
These overlaps reflect genuine semantic similarities rather than model deficiencies.

Overall, the study highlights that BERT-based fine-tuning provides a strong and generalizable foundation for organizing and classifying scientific literature.  
With further refinement—such as adopting domain-specific encoders like SciBERT, implementing hierarchical labeling, or extending input sequence lengths—performance can be further improved for practical deployment in digital libraries and academic search systems.

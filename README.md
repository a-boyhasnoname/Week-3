# Week 3: Unsupervised Learning & Model Evaluation

## Objective
1. Understand clustering algorithms (K-Means, Hierarchical Clustering) and dimensionality reduction (PCA).
2. Learn cross-validation, confusion matrix, precision, recall, F1-score, ROC-AUC, and hyperparameter tuning.
3. Perform clustering on the dataset and prepare a model evaluation report.

## Project Structure
```
Week3-Unsupervised-Learning-Evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── employee_attrition_final.csv       # Preprocessed dataset from Week 1
├── src/
│   ├── 01_clustering_and_pca.py           # K-Means, Hierarchical Clustering, PCA
│   ├── 02_model_evaluation_tuning.py      # Cross-validation, ROC-AUC, GridSearchCV
│   └── generate_report.py                 # Generates Week3_Report.docx
├── outputs/                               # Generated plots and metrics
└── report/
    └── Week3_Report.docx                  # Final submission report
```

## How to Run
```bash
python src/01_clustering_and_pca.py
python src/02_model_evaluation_tuning.py
python src/generate_report.py
```

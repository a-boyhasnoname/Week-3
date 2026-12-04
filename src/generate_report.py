# Script to generate the Week 3 report

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
REPORT_PATH = os.path.join(BASE_DIR, "report", "Week3_Report.docx")

doc = Document()

style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)

# Title
doc.add_heading("Week 3 Report: Unsupervised Learning & Model Evaluation", level=0)
doc.add_paragraph("Internship Weekly Task Submission")
doc.add_paragraph("")

# 1. Introduction
doc.add_heading("1. Introduction", level=1)
doc.add_paragraph(
    "In Week 3 of my internship, I explored unsupervised machine learning techniques—specifically "
    "clustering and dimensionality reduction—along with deeper model evaluation and hyperparameter tuning. "
    "Unlike supervised learning from Week 2 where we had labeled target values, unsupervised learning "
    "finds hidden patterns or groupings in data without using labels. In the second part of the week, "
    "I focused on evaluating classification models more thoroughly using cross-validation, confusion matrices, "
    "ROC-AUC curves, and GridSearchCV."
)

# 2. Objectives
doc.add_heading("2. Objectives", level=1)
doc.add_paragraph("1. Understand clustering algorithms such as K-Means and Hierarchical Clustering along with dimensionality reduction (PCA).", style="List Number")
doc.add_paragraph("2. Learn cross-validation, confusion matrix, precision, recall, F1-score, ROC-AUC, and hyperparameter tuning.", style="List Number")
doc.add_paragraph("3. Deliverable: Perform clustering on a dataset and prepare a model evaluation report.", style="List Number")

# 3. Unsupervised Learning (Clustering & PCA)
doc.add_heading("3. Unsupervised Learning: Clustering & PCA", level=1)
doc.add_paragraph(
    "I used the preprocessed employee dataset (500 rows, 14 features after dropping the target column "
    "Attrition_Encoded). To find natural groupings among employees:"
)
doc.add_paragraph(
    "K-Means Clustering: I tested K from 2 to 10 using the Elbow Method and Silhouette Score. "
    "The highest Silhouette Score was 0.1689 at K=3, so I used 3 clusters (sizes: 144, 149, and 207).",
    style="List Bullet"
)
doc.add_paragraph(
    "Hierarchical Clustering: I applied Agglomerative Clustering with Ward linkage (K=3) and plotted "
    "a dendrogram to visualize how samples merge. It achieved a Silhouette Score of 0.1555.",
    style="List Bullet"
)
doc.add_paragraph(
    "Principal Component Analysis (PCA): Since the dataset has 14 dimensions, I used PCA to reduce it "
    "to 2 components (PC1 and PC2) for visualization. Together, PC1 (28.87%) and PC2 (24.46%) explained "
    "53.33% of the total variance.",
    style="List Bullet"
)

# 4. Model Evaluation & Hyperparameter Tuning
doc.add_heading("4. Model Evaluation & Hyperparameter Tuning", level=1)
doc.add_paragraph(
    "To properly evaluate classification models on the Attrition target, I used 5-Fold Stratified Cross-Validation "
    "and GridSearchCV:"
)
doc.add_paragraph(
    "5-Fold Cross-Validation: Logistic Regression achieved 73.00% (+/- 0.00%) mean accuracy, while "
    "Random Forest achieved 71.00% (+/- 1.26%).",
    style="List Bullet"
)
doc.add_paragraph(
    "Hyperparameter Tuning (GridSearchCV): I tuned Random Forest (n_estimators, max_depth, min_samples_split) "
    "and Logistic Regression (C, class_weight) optimizing for F1-Score. Setting class_weight='balanced' with C=0.1 "
    "improved Logistic Regression's ability to detect the minority class (Attrition=Yes), achieving Recall=37.04% "
    "and F1-Score=28.99% on the test set (ROC-AUC=0.4668). Tuned Random Forest (max_depth=3, n_estimators=50) "
    "achieved 73.00% accuracy and ROC-AUC=0.6098.",
    style="List Bullet"
)

# 5. Visualizations
doc.add_heading("5. Visualizations", level=1)
plots = [
    ("01_elbow_silhouette.png", "Figure 1: Elbow Method and Silhouette Score for K-Means"),
    ("02_dendrogram.png", "Figure 2: Hierarchical Clustering Dendrogram (Ward Linkage)"),
    ("03_pca_clusters.png", "Figure 3: K-Means vs Hierarchical Clusters in 2D PCA Space"),
    ("04_tuned_confusion_matrices.png", "Figure 4: Confusion Matrices for Tuned Models"),
    ("05_tuned_roc_curves.png", "Figure 5: ROC-AUC Curves for Tuned Models"),
]

for filename, caption in plots:
    img_path = os.path.join(OUTPUT_DIR, filename)
    if os.path.exists(img_path):
        doc.add_paragraph("")
        doc.add_picture(img_path, width=Inches(5.2))
        p = doc.add_paragraph(caption)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.runs[0].italic = True
        p.runs[0].font.size = Pt(9)

# 6. Conclusion
doc.add_heading("6. Conclusion", level=1)
doc.add_paragraph(
    "This week helped me understand how unsupervised learning can group data without labels and how PCA "
    "makes high-dimensional data easier to visualize. I also learned that cross-validation gives a much more "
    "reliable estimate of model performance than a single train-test split, and that hyperparameter tuning "
    "(especially handling class imbalance with class_weight='balanced') can significantly change precision, "
    "recall, and F1-score."
)

os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
doc.save(REPORT_PATH)
print(f"Report saved to: {REPORT_PATH}")

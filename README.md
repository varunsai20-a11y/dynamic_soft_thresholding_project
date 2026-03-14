
# Dynamic Soft-Thresholding for Feature Selection in High-Dimensional Regression

This research-style project implements a **Dynamic Adaptive LASSO model using
Proximal Gradient Descent** for feature selection in high-dimensional regression.

Dataset:
Ames Housing – House Prices: Advanced Regression Techniques

Models Compared:
- Ridge Regression
- Standard LASSO
- Dynamic Adaptive LASSO (Proposed)

Key Features:
✔ Proximal Gradient Optimization
✔ Dynamic Soft-Thresholding
✔ Feature Selection
✔ 50 Training Epochs
✔ Ridge vs LASSO Comparison
✔ Ames Housing Dataset

Project Structure:

notebooks/
    exploratory_analysis.ipynb

src/
    train_model.py
    evaluate_models.py

results/
    plots/
    logs/

report/
    research_report.md

data/
    place train.csv and test.csv here

Run training:

python src/train_model.py

Evaluate:

python src/evaluate_models.py

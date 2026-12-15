# Wine Classification - Decision Tree Project

A beginner-friendly machine learning project using the built-in Wine dataset from scikit-learn.

## Dataset
- 178 rows
- 13 numeric input features
- 3 wine classes
- Loaded locally through scikit-learn; no manual download required

## Workflow
1. Load the dataset
2. Clean duplicates and convert feature columns to numeric
3. Save original and cleaned CSV files
4. Perform exploratory data analysis (class distribution, histograms, correlation heatmap)
5. Split data into 80% training and 20% testing sets
6. Train a Decision Tree Classifier
7. Predict test labels and evaluate the model
8. Save graphs, predictions, metrics, and the trained pipeline

## Setup (Windows PowerShell)

Open PowerShell in this project folder and run:

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py wine_decision_tree.py
```

If PowerShell blocks activation, run this once in the same terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

You can also skip the virtual environment and run:

```powershell
py -m pip install -r requirements.txt
py wine_decision_tree.py
```

## Output folders
- `data/`: original and cleaned CSV datasets
- `outputs/`: EDA charts, confusion matrix, decision tree plot, predictions, and metrics
- `models/`: saved scikit-learn pipeline

The data, graphs, and model files are generated when you run the script.
This is an educational classification project, not a tool for judging wine safety or quality.

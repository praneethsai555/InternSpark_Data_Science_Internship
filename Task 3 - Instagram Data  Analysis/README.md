Task 3 
# InternSpark – Instagram Data Analysis

A Python exploratory data analysis project for InternSpark Task 3.

## Objectives
- Parse post dates/times and examine posting patterns.
- Calculate likes + comments and, where follower counts exist, interactions per follower.
- Explore hashtags and content types when those fields are present.
- Produce charts and an evidence-based strategy report for Alfido Tech.

## Dataset
Download the dataset specified in the internship task:
https://www.kaggle.com/datasets/bhanupratapbiswas/instagram

Extract the CSV file(s) into `data/`. Do not rename the original columns; the notebook attempts to detect common column names. If detection is wrong, edit the mapping cell.

## Setup (Windows PowerShell)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
jupyter notebook
```
Open `notebooks/Instagram_Data_Analysis.ipynb` and run all cells.

## Outputs
Charts and `findings.md` are generated in `outputs/`.

## Important limitations
The notebook only calculates metrics supported by the available data. Follower growth requires multiple dated follower snapshots per account. If only a comments table is supplied, post-level likes/comments per follower, media-type comparisons, and posting-time conclusions may not be possible. Convert UTC timestamps to the audience's timezone before scheduling.

## Deliverables
1. Jupyter notebook with analysis and visualizations.
2. One-page strategy document (see `reports/Instagram_Strategy_Report.md`).

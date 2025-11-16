from pathlib import Path
from src.accuracy import eval_csv

pred_csv = Path("./data/resultats.csv")
gt_csv = Path("./data/target.csv")
eval_csv(pred_csv, gt_csv)
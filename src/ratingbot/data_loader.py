#data_loader.py
#Loading of datasets for the rating bot

import pandas as pd
from typing import Tuple
import chardet

def load_csv(path: str, text_col: str = "text", label_col: str = "label"):
   """
   Load a csv with atleast 2 columns: text and label

   Args:
       path (str): path to the csv file(s)
       text_col (str): column name for the text input
       label_col (str): column name for the target labels

   Returns:
       Tuple[pd.Series, pd.Series]: (texts, labels)
   """
   with open(path, 'rb') as f:
       result = chardet.detect(f.read())
   print(result['encoding'])

   # loading the csv file
   df = pd.read_csv(path, encoding=result['encoding'])

   # Alignment for the file format
   if text_col not in df.columns or label_col not in df.columns:
       raise ValueError(f"CSV file must contain columns {text_col} and {label_col}")

   # Data extraction
   texts = df[text_col].astype(str)
   labels = df[label_col]

   return texts, labels
# model.py file
# This file defines and trains the classifier for the RatingBot

import numpy as np
from sklearn.linear_model import LogisticRegression
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder


class RatingModel:
   def __init__(self, model_type="logreg"):
        """
        Initializes a Rating Model.
        model_type: str, "logreg" (Logistic Regression) or "rf" (Random Forest)
        """
        self.model_type = model_type
        self.model = None
        # Store encoder
        self.label_encoder = None

        if model_type == "logreg":
            self.model = LogisticRegression(max_iter=1000)
        elif model_type == "rf":
            self.model = RandomForestClassifier(n_estimators=200, random_state = 42)
        elif model_type == "xgb":
             # importing the module locally
             try:
                  from xgboost import XGBClassifier
             except ImportError as e:
                  raise ImportError(
                       "XGBoost is not installed. Install with 'pip install xgboost'."
                  ) from e
             self.model = XGBClassifier(
                  n_estimators=300,
                  learning_rate=0.1,
                  max_depth=6,
                  subsample=0.8,
                  random_state=42,
                  #use_label_encoder=False,
                  eval_metric="mlogloss",
             )
        elif model_type=="lgbm":
             try:
                  from lightgbm import LGBMClassifier
             except ImportError as e:
                  raise ImportError(
                       "LightGBM is not installed. Install with 'pip install lightgbm'."
                  ) from e
             self.model = LGBMClassifier(
                  n_estimators=300,
                  learning_rate=0.1,
                  max_depth=-1,
                  subsample=0.8,
                  colsample_bytree=0.8,
                  random_state=42,
             )
        else:
            raise ValueError("Unsupported model_type. Choose 'logreg', 'rf', 'xgb', or 'lgbm'.")

   def train(self, X, y):
        """
        Training the model

        Args:
           X: Feature matrix (from TF-IDF)
           y: Labels
        """
        # Before training, encode the labels wherever needed
        if self.model_type in ["xgb", "lgbm"]:
             self.label_encoder = LabelEncoder()
             y = self.label_encoder.fit_transform(y)
        self.model.fit(X,y)
        return self

   def predict(self, X):
        """
        Predicting the labels for the productino data

        Args:
           X: Feature matrix (from TF-IDF)

       Returns:
           List of predicted labels
        """
        y_pred = self.model.predict(X)
        # Decode labels if encoded (depending on the model used)
        if self.label_encoder is not None:
             y_pred = self.label_encoder.inverse_transform(y_pred)
        return y_pred

   def predict_proba(self, X):
        """
        Predict class probabilities for the new data
        """
        if not hasattr(self.model, "predict_proba"):
             raise AttributeError(f"{self.model_type} model does not support probability predicitions.")
        probs = self.model.predict_proba(X)
        return probs

   def evaluate(self, X, y):
        """
        Evaluate the model on feature matrix X and labels y.
        Returns a JSON-serializable dict with accuracy and classification report.
        """
        y_pred = self.model.predict(X)

        if self.label_encoder is not None:
             # Encode true labels for evaluation
             y_encoded = self.label_encoder.transform(y)
             acc = float(accuracy_score(y_encoded, y_pred))

             # Decode predictions back to original strings labels
             y_pred_decoded = self.label_encoder.inverse_transform(y_pred)
             report_dict = classification_report(
                  y, y_pred_decoded,
                  output_dict=True, zero_division=0,
                  target_names=self.label_encoder.classes_
             )
        else:
             acc = float(accuracy_score(y, y_pred))
             report_dict = classification_report(
                  y, y_pred,
                  output_dict=True, zero_division=0
             )

        #convert numpy types to python native types recursively
        def _convert(o):
             if isinstance(o,dict):
                  return {k: _convert(v) for k,v in o.items()}
             if isinstance(o,(np.floating, np.integer)):
                  return float(o)
             return o

        """
        How to interpret
        accuracy: overall fraction correct.
        per-class precision: of items predicted as class X, how many actually were X.
        per-class recall: of true items of class X, how many the model found.
        f1-score: harmonic mean of precision and recall — good single-number indicator.
        macro avg: average of class metrics (treat classes equally).
        weighted avg: average weighted by class support (good when classes are imbalanced).
        """

        return {
             "accuracy": acc,
             "classification_report": _convert(report_dict),
        }


   def save(self, path):
        #joblib.dump(self.model, f"{path}.model.joblib")
        joblib.dump({
             "model": self.model,
             "label_encoder": self.label_encoder
        }, f"{path}.model.joblib")
        return self

   def load(self, path):
        obj = joblib.load(f"{path}.model.joblib")
        self.model = obj["model"]
        self.label_encoder = obj.get("label_encoder", None)
        return self
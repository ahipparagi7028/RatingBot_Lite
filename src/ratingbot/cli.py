import argparse
import json
from pathlib import Path

from .data_loader import load_csv
from .preprocessor import Preprocessor
from .model import RatingModel


def train_model(args):
   texts, labels = load_csv(args.data)

   preprocessor = Preprocessor()
   X = preprocessor.fit_transform(texts)

   model = RatingModel(model_type=args.model_type)
   model.train(X, labels)

   # Save artifacts
   Path(args.model_path).parent.mkdir(parents=True, exist_ok=True)
   model.save(args.model_path)
   preprocessor.save(f"{args.model_path}.tfidf.joblib")

   output = {
       "status": "trained",
       "model_type": args.model_type,
       "model_path": args.model_path,
       "num_samples": len(texts),
   }
   print(json.dumps(output, indent=2))


def predict_text(args):
   preprocessor = Preprocessor().load(f"{args.model_path}.tfidf.joblib")
   model = RatingModel(model_type=args.model_type).load(args.model_path)

   X = preprocessor.transform([args.text])
   pred = model.predict(X)[0]
   probs = model.predict_proba(X)[0]
   classes = (
       model.label_encoder.classes_
       if model.label_encoder is not None
       else model.model.classes_
   )
   prob_dict = {label: float(prob) for label, prob in zip(classes, probs)}

   risk_map = {"positive": "LOW", "neutral": "MEDIUM", "negative": "HIGH"}
   risk_signal = risk_map.get(pred, "UNKNOWN")

   output = {
       "input_text": args.text,
       "predicted_label": pred,
       "probabilities": prob_dict,
       "risk_signal": risk_signal,
   }
   print(json.dumps(output, indent=2))


def evaluate_model(args):
   texts, labels = load_csv(args.data)

   preprocessor = Preprocessor().load(f"{args.model_path}.tfidf.joblib")
   model = RatingModel(model_type=args.model_type).load(args.model_path)

   X = preprocessor.transform(texts)
   metrics = model.evaluate(X, labels)

   output = {
       "model": args.model_type,
       "model_path": args.model_path,
       "num_samples": len(texts),
       "metrics": metrics,
   }
   print(json.dumps(output, indent=2))


def main():
   parser = argparse.ArgumentParser(description="RatingBot CLI")
   subparsers = parser.add_subparsers(dest="command", required=True)

   # Train
   train_parser = subparsers.add_parser("train")
   train_parser.add_argument("--data", required=True, help="Path to training CSV")
   train_parser.add_argument("--model-path", required=True, help="Where to save model")
   train_parser.add_argument("--model-type", default="logreg", choices=["logreg", "rf", "xgb", "lgbm"], help="Choose model type")
   train_parser.set_defaults(func=train_model)

   # Predict
   predict_parser = subparsers.add_parser("predict")
   predict_parser.add_argument("--text", required=True, help="Input text to classify")
   predict_parser.add_argument("--model-path", required=True, help="Path to saved model")
   predict_parser.add_argument("--model-type", default="logreg", choices=["logreg", "rf", "xgb", "lgbm"], help="Choose model type")
   predict_parser.set_defaults(func=predict_text)

   # Evaluate
   eval_parser = subparsers.add_parser("evaluate")
   eval_parser.add_argument("--data", required=True, help="Path to evaluation CSV")
   eval_parser.add_argument("--model-path", required=True, help="Path to saved model")
   eval_parser.add_argument("--model-type", default="logreg", choices=["logreg", "rf", "xgb", "lgbm"], help="Choose model type")
   eval_parser.set_defaults(func=evaluate_model)

   args = parser.parse_args()
   args.func(args)


if __name__ == "__main__":
   main()
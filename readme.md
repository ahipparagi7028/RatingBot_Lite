# RatingBot-Lite



RatingBot-Lite is a lightweight text classification project inspired by Deutsche Bank’s Technology, Data, and Innovation (TDI) initiatives. It showcases how Natural Language Processing (NLP) can be applied to financial text data to automatically assess sentiment and map it to a \*\*risk signal\*\* (LOW, MEDIUM, HIGH).



This project was designed as a learning and demonstration exercise, aligning with my application to the \*\*Deutsche Bank TDI Graduate Program\*\*, where innovation in applied machine learning and risk-aware decision systems are central.



---



## Features



\- Loads financial text data (Financial PhraseBank).



\- Preprocesses text using \*\*TF-IDF\*\*.



\- Supports multiple models:

&nbsp; - Logistic Regression

&nbsp; - Random Forest

&nbsp; - XGBoost

&nbsp; - LightGBM



\- Command Line Interface (CLI) with three modes:

&nbsp; - \*\*Train\*\* → train a model on labeled data.

&nbsp; - \*\*Predict\*\* → predict sentiment + risk signal for new input.

&nbsp; - \*\*Evaluate\*\* → evaluate model on test data with metrics.

\- Saves trained models and preprocessing pipelines.



---



## Installation



###### 1\. Clone the repository:



&nbsp;  git clone git@github.com:AvinashHipparagi/ratingbot-lite.git

&nbsp;  cd ratingbot-lite





###### 2\. Install dependencies:



&nbsp;  pip install -r requirements.txt





###### 3\. Train a model:



&nbsp;  python -m src.ratingbot.cli train --data data/financial\_phrasebank.csv --model-path artifacts/model --model-type logreg





###### 4\. Predict sentiment:



&nbsp;  python -m src.ratingbot.cli predict --text "The company reported record profits" --model-path artifacts/model --model-type logreg





###### 5\. Sample Output:



{

&nbsp; "input\_text": "The company reported record profits",

&nbsp; "predicted\_label": "positive",

&nbsp; "probabilities": {"negative": 0.05, "neutral": 0.10, "positive": 0.85},

&nbsp; "risk\_signal": "LOW"

}





###### 6\. Evaluate Model:



python -m src.ratingbot.cli evaluate --data data/financial\_phrasebank.csv --model-path artifacts/model --model-type logreg







---





#### Future Extensions (Tentative: End of October, 2025)



* Extend dataset with live financial news feeds.
* Deploy a simple API endpoint for real-time scoring.
* Compare against advanced transformer models (e.g., BERT, FinBERT).

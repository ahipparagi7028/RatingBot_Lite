#This module is for the purpose of text preprocessing using TF-Idf

from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
# used to save and load the fitted vectorizer later


class Preprocessor:
   def __init__(self, max_features: int = 5000):
       """
       Intialize an Tf-Idf vectorizer

       Args:
           max_features (int): Max no. of features to keep (vocab size)
       """
       self.vectorizer = TfidfVectorizer(
           stop_words = "english",
           max_features = max_features
       )

   def fit_transform(self, texts):
       """
       Fitting the td-idf vectorizer on the training texts and transform them
       """
       return self.vectorizer.fit_transform(texts)

   def transform(self, texts):
       """
       Using the fitted vectorizer on new texts
       """

       return self.vectorizer.transform(texts)

   def save(self, path: str):
       """
       Saving the vectorizer to a file
       """
       return joblib.dump(self.vectorizer, path)

   def load(self, path: str):
       """
       Why are we defining a function to save and load the vectorizer? will there be constant training of
       vectorizer, which we would be saving and loading time and again?
       """
       self.vectorizer =  joblib.load(path)
       return self.vectorizer
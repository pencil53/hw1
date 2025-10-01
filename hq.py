import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics
df = pd.read_csv("adult (3).csv")
df.columns = ["a","b","c","d","e","f","g","h","i","j","k","l","m","n","o"]
print(df.head())
print(df.info())

label_encoder = {}
for i in df.columns:
    if df[i].dtype == "object":
        l = LabelEncoder()
        df[i] = l.fit_transform(df[i].astype(str))
        label_encoder[i] = l

Y = df["o"]
X = df.drop("o",axis=1)
print(X.head())
#splitting data into training and testing
X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

q = DecisionTreeClassifier(max_depth=3, random_state=1)
q.fit(X_train,Y_train)
predictions = q.predict(X_test)
print("Acuraccy",metrics.accuracy_score(predictions,Y_test) ) 
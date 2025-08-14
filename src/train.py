import pandas as pd, os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
os.makedirs("outputs", exist_ok=True)
data = [("J'adore ce produit",1),("Service excellent",1),("Très déçu",0),("Horrible",0),("Top",1),("Mauvaise qualité",0)]*80
df = pd.DataFrame(data, columns=["text","label"])
X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])
pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1,2))), ("clf", LogisticRegression(max_iter=1000))])
pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)
acc = accuracy_score(y_test, pred)
open("outputs/report.txt","w").write(classification_report(y_test, pred))
open("outputs/accuracy.txt","w").write(f"{acc:.3f}\n")
print(f"✅ Accuracy: {acc:.3f}")
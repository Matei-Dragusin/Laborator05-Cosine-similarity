import json
import re

import pandas as pd
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def clean_text(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["button", "h2", "h3"]):
        tag.decompose()
    text = soup.get_text(" ").lower()
    text = re.sub(r"[^a-z]+", " ", text)
    return text.strip()


with open("tesco_sample.json", encoding="utf-8") as f:
    df = pd.DataFrame(json.load(f))

df["text"] = df["description"].apply(clean_text)

df = df.drop_duplicates("text").drop_duplicates("name").reset_index(drop=True)

tfidf = TfidfVectorizer(stop_words="english")
matrix = tfidf.fit_transform(df["text"])
similarity = cosine_similarity(matrix)

names = df["name"]
pd.DataFrame(similarity, index=names, columns=names).to_csv("similarity_matrix.csv")
print("Matrix shape:", similarity.shape)
print(similarity.round(3))

pairs = []
for i in range(len(df)):
    for j in range(i + 1, len(df)):
        pairs.append((similarity[i][j], names[i], names[j]))
pairs.sort(reverse=True)

print("\nMost similar products:")
for score, a, b in pairs[:15]:
    print(f"{score:.3f}  {a}  |  {b}")

print("\nChosen pair:")
for score, a, b in pairs:
    if "5W40 Fully" in a + b and "5W30 F." in a + b:
        print(f"{score:.3f}  {a}  |  {b}")

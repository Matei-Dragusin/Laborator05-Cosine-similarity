Laborator 05 - Cosine similarity

Dataset: tesco_sample.json (266 produse), campul folosit: description.
Dupa eliminarea duplicatelor raman 178 produse.

Pasi:
1. Eliminare tag-uri HTML, lowercase, eliminare cifre si semne.
2. TF-IDF (TfidfVectorizer, fara stopwords din engleza).
3. Cosine similarity -> matrice 178 x 178 (similarity_matrix.csv).

Doua produse asemanatoare (scor 0.973):
- Tesco 5W40 Fully Synthetic Oil 2L
- Tesco 5W30 F. Synthetic Oil Bmw/Vx/Mb 2L
Are sens: ambele sunt uleiuri de motor sintetice Tesco de 2L, difera
vascozitatea si masinile pentru care sunt recomandate.

Rulare:
pip install -r requirements.txt
python3 main.py

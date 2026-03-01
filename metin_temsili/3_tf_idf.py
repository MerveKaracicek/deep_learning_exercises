"""
Örnek birkaç cümle üzerinden TF-IDF uygulayarak cümleleri vektörleştirme
Adımlar:
    - Küçük bir belge oluştur
    - TF-IDF Vectorizer ile belgeleri sayısal vektörlere dönüştür
    -kelime kümesi çıkart
    - Belgelerin TF-IDF vektör temsillerini elde edelim
    -Tüm belgeler için kelimelerin ortalama TF-IDF değerlerini hesaplayalım

    pip install pandas scikit-learn numpy
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# Örnek belgeler
belgeler=["Köpek çok tatlı bir hayvandır.", #1.belge
          "Köpek ve kuşlar çok tatlı hayvanlardır.", #2.belge
          "İnekler süt üretirler."#3.belge
           "Köpek köpek köpek köpek" #4.belge
]

# TF-IDF Vectorizer oluştur
tfidf_modeli = TfidfVectorizer()

#belgeleri sayısal vektörlere dönüştür
belge_vektorleri = tfidf_modeli.fit_transform(belgeler)
#kelime kümesi çıkart (vocabulary)
kelime_kumesi = tfidf_modeli.get_feature_names_out()

#Belgelerin TF-IDF değerlerini numpy formatına dönüştürelim
vektor_temsili = belge_vektorleri.toarray()

print(f"TF-IDF MATRİSİ:\n{vektor_temsili}\n")

#Daha okunaklı olması için DataFrame'e dönüştürelim
df_tfidf= pd.DataFrame(vektor_temsili, columns=kelime_kumesi)
print(f"TF-IDF DataFrame:\n{df_tfidf}\n")

#her kelimenin belgeler arasında ortalama TF-IDF değerini hesaplayalım
ortalama_tfidf = df_tfidf.mean(axis=0)
print(f"Kelimelerin Ortalama TF-IDF Değerleri:\n{ortalama_tfidf}\n")
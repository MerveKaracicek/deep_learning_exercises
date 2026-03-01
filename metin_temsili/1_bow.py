"""
Amaç:
-metin temsili (bag of words) : metin listesi --> sayısal vektör
-skLearn CountVectorizer sınıfı : kelimelerin kaç kez geçtiğini sayar ve vektör temsiline dönüştürür

Sonuç:
Kelime kümesi (vocabulary)
-Her metin kümesi sayısal vekttörler ile temsil edilecek

pip install scikit-learn
"""
from sklearn.feature_extraction.text import CountVectorizer

#Örnek metinlerden oluşan küçük bir veri seti:
dokumanlar=[
    "Kedi evde.",
    "Kedi bahçede."
]

#CountVectorizer sınıfını kullanarak metinleri sayısal vektörlere dönüştürelim:
kelime_sayaci=CountVectorizer()
dokuman_vektorleri= kelime_sayaci.fit_transform(dokumanlar)

#Kelime listesi
kelime_kumesi = kelime_sayaci.get_feature_names_out()
print("Kelime Kümesi:", kelime_kumesi)

vektor_temsili = dokuman_vektorleri.toarray()
print("Vektör Temsili:\n", vektor_temsili)
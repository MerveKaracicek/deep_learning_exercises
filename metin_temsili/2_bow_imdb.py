"""
Amaç:
    -IMDB film yorumları içeren veri seti ile çalış
        -csv dosyasından veriyi oku (IMDB Dataset.csv)
        -Text cleaning (küçük harfe çevirme,rakam ve özel karakterleri kaldırma,stopwords kaldırma)
        -Metinleri sayısal vektöre dönüştür (bag of words)
        -Kelime frekanslarını hesapla ve en sık geçen 5 kelimeyi listele

-pip install pandas scikit-learn

"""
#gerekli kütüphaneleri içe aktar
import pandas as pd  # csv okumak için
from sklearn.feature_extraction.text import CountVectorizer  # bag of words için
import re # regular expresson ile veri temizleme için
from collections import Counter # kelime frekanslarını hesaplamak için
import nltk
from nltk.corpus import stopwords

#Veriyi yani csv dosyasını oku
veri = pd.read_csv("IMDB Dataset.csv")
print(veri.head())  # veri setinin ilk 5 satırını göster

#yorumları al
yorumlar= veri['review']

#etiketleri al
etiketler = veri['sentiment']

#Text cleaning
def metin_temizle(metin):
    metin=metin.lower()  #küçük harfe çevir
    metin=re.sub(r"\d+","", metin)  #rakamları kaldır
    metin=re.sub(r"[^\w\s]","", metin)  #özel karakterleri kaldır

    #çok kısa kelimeleri 2 harften kısa olanları kaldır
    metin = " ".join([kelime for kelime in metin.split() if len(kelime) > 2])

    #stopwords kaldır
    stop_words = set(stopwords.words("english"))
    metin = " ".join([kelime for kelime in metin.split() if kelime not in stop_words])

    #temizlenmiş veriyi return et
    return metin

#yorumları temizle
temizlenmis_yorumlar= [metin_temizle(yorum) for yorum in yorumlar]

#Bag of Words ile metinleri sayısal vektöre dönüştür
bow_modeli = CountVectorizer()

#İlk 75 yorumu sayısal vektöre dönüştür
yorum_vektorleri=bow_modeli.fit_transform(temizlenmis_yorumlar[:75])
print("Yorum Vektörleri:", yorum_vektorleri)

#vocabulary
kelime_kumesi = bow_modeli.get_feature_names_out()

#to numpy array

vektor_temsili = yorum_vektorleri.toarray()
print("Bag of Words Vektör Temsili:", vektor_temsili)

#vektör temsillerini dataframe'e çevir
df_bow = pd.DataFrame(vektor_temsili, columns=kelime_kumesi)
print(df_bow.head())

#kelime frekanslarını hesapla
# her kelime toplam kaç kere geçiyor
kelime_sayilari = yorum_vektorleri.sum(axis=0).A1  # her sütunun toplamını al

#kelime ve frekanslarını birleştir
kelime_frekanslari = dict(zip(kelime_kumesi, kelime_sayilari))
en_cok_gecen_kelimeler = Counter(kelime_frekanslari).most_common(5)

print("En Sık Geçen 5 Kelime ve Frekansları:", en_cok_gecen_kelimeler)
"""
IMDB film yorumları üzerinden word2vec tabanlı kelime vektörleri üretmek ve
K-Means algoritması ile kümelere ayırmak

Adımlar:
1- Veri seti yükleme
2-metinleri temizleme(küçük harf dönüşümü,özel karakterlerden kurtulma,kısa kelimeleri kaldırma)
-tokenization
-word2vec modelini tanımla ve embedding vektörlerini oluştur
-ilk 500 kelime k-means ile 2li kümeleme yap (pozitif ve negatif yorumlar)
-PCA ile 50 boyutlu vektörleri 2 boyuta indirge
- sonuçları 2 boyutta görselleştir

pip install pandas matplotlib scikit-learn gensim
"""
import pandas as pd
import re
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
from nltk.corpus import stopwords
import nltk

#veriyi yükleme
veri= pd.read_csv("IMDB Dataset.csv")

# yorumlar
yorumlar= veri["review"]

print(veri.head())
stopwords= set(stopwords.words("english"))
#metin temizleme fonksiyonu
def metin_temizle(metin):
    metin=metin.lower()
    metin=re.sub(r"\d+", "", metin) #sayıları kaldır
    metin=re.sub(r"[^\w\s]", "", metin) #özel karakterleri kaldır
    metin= " ".join(kelime for kelime in metin.split() if len(kelime)>2 and kelime not in stopwords) #kısa kelimeleri kaldır ve stopword'leri kaldır ,stopword'leri kaldır
    return metin

#yorumları temizleme
temizlenmis_yorumlar = [metin_temizle(yorum) for yorum in yorumlar]
print(temizlenmis_yorumlar[:5])

#tokenization
tokenized_yorumlar= [simple_preprocess(yorum) for yorum in temizlenmis_yorumlar]

#word2vec modeli
word2vec_model = Word2Vec(sentences=tokenized_yorumlar, vector_size=50, window=5, min_count=1, sg=0)

#kelime vektörlerini alma
kelime_vektorleri = word2vec_model.wv #sözlük yapısı gibi düşünebiliriz, kelime_vektorleri["kelime"] ile o kelimenin vektörünü alabiliriz

#ilk 500 kelimeyi al
kelimeler = list(kelime_vektorleri.index_to_key)[:500]
vektorler = [kelime_vektorleri[kelime] for kelime in kelimeler]

#K-Means ile kümeleme
kmeans = KMeans(n_clusters=2) #2 küme belirle

kmeans.fit(vektorler) #transform yok çünkü veri dönüşümü yapmıyoruz, sadece kümeleme yapıyoruz
kume_etiketleri = kmeans.labels_ # her kelime için küme etiketleri (0 veya 1)

#PCA ile boyut indirgeme
pca=PCA(n_components=2)
indirgenmis_vektorler = pca.fit_transform(vektorler)  # 500 nokta her biri (x,y) koordinatlarında

#görselleştirme

plt.figure() # Boş beyaz sayfa oluşturur
plt.scatter(indirgenmis_vektorler[:,0], # tüm nokta için x koordinatları
             indirgenmis_vektorler[:,1], # tüm nokta için y koordinatları
               c=kume_etiketleri, # her noktayı ait küme etiketlerine göre renklendir
                 cmap="viridis") # renk paleti , sarıdan mora doğru renkler

#küme merkezi işaretle
merkezler= pca.transform(kmeans.cluster_centers_) #kmeans.cluster_centers_ : K-Means tarafından bulunan küme merkezlerinin vektörleri (50 boyutlu) biz bunu PCA ile 2 boyuta indiriyoruz
plt.scatter(merkezler[:,0], merkezler[:,1], c="red", marker="X", s=150, label="Merkez")

for i,kelime in enumerate(kelimeler):
    plt.text(indirgenmis_vektorler[i,0], indirgenmis_vektorler[i,1], kelime, fontsize=8)

plt.title("Word2Vec + K-Means kümeleme")
plt.legend()  #kodda belirttiğimiz label'leri gösterir
plt.show()
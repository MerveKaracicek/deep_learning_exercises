"""
SMS spam veri seti üzerinden tf idf ile analiz
Adımlar:
    - csv dosyasından sms verilerini yükle
    -TF-IDF vektörizer ile sms verisini sayısal vektörlere dönüştür
    - Her kelimenin ortalama tf-idf skorunu hesapla
    -sonuçları df e aktar ve en yüksek skora sahip 10 kelimeyi görüntüle

    python -m pip install pandas scikit-learn

"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords
import nltk
nltk.download("stopwords")

#csv dosyasını yükle pandas df olarak
veri=pd.read_csv("sms_spam.csv")
print(veri.head())
#text sütununda yer alan sms mesajlarını al

mesajlar = veri["text"]
stopwords_listesi= set(stopwords.words("english"))

temizlenmis_mesajlar = []

for mesaj in mesajlar:
    temiz_mesaj = " ".join([kelime for kelime in mesaj.lower().split() if kelime not in stopwords_listesi])
    temizlenmis_mesajlar.append(temiz_mesaj)

#tf-idf vektörizer oluştur
tf_idf_model = TfidfVectorizer()

#Mesajları tf-idf vektörlerine dönüştür
tf_idf_vektorleri= tf_idf_model.fit_transform(temizlenmis_mesajlar)


#Vocabulary
kelime_kumesi=tf_idf_model.get_feature_names_out()

#Her kelimenin ortalama tf-idf skorunu hesapla - axis=0 ile sütun bazında ortalama al - A1 ile tek boyutlu diziye çevir
ortalama_tf_idf_skorlari=tf_idf_vektorleri.mean(axis=0).A1

#Sonuçları df e aktar
sonuc_df = pd.DataFrame({"Kelime": kelime_kumesi, "Ortalama_TF_IDF_Skoru": ortalama_tf_idf_skorlari})

sonuc_df_sirala = sonuc_df.sort_values(by="Ortalama_TF_IDF_Skoru", ascending=False)
print(sonuc_df_sirala.head(10))
"""
Stopwords çıkarma yöntemleri
    - İngilizce stopwords çıkartma -- nltk kütüphanesi
    - Türkçe stopwords çıkartma -- nltk kütüphanesi
    -manuel olarak stopwords listesi oluşturma (kütüphane olmadan)
"""
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords') # stopwords veri setini indir

stop_words_en= set(stopwords.words('english')) # İngilizce stopwords listesi

#Örnek metin
text_en= "This is just an simple example to show how stop words can be removed from sentences."
# Metni kelimelere böl
words_en= text_en.split()
print(words_en)

filtered_words_en = [word for word in words_en if word.lower() not in stop_words_en] # stopwords olmayan kelimeleri filtrele
print(f"Original: {text_en}")
print(f"Filtered: {filtered_words_en}")

# Türkçe stopwords analizi
stop_words_tr = set(stopwords.words('turkish')) # Türkçe stopwords listesi
text_tr = "Merhaba bugün sizler ile birlikte Google NLP eğitimi yapıyoruz. Bu eğitim sizler için çok faydalı olacaktır."
words_tr = text_tr.split()
filtered_words_tr= [word for word in words_tr if word.lower() not in stop_words_tr] # stopwords olmayan kelimeleri filtrele
print(f"Original: {text_tr}")
print(f"Filtered: {filtered_words_tr}")

# Manuel stopwords listesi oluşturma
custom_tr_stop_words= ["bu","ile","de","da","mi"]
custom_text ="Bu bir denemedir, bunun için amacımız metinlerdeki bazı kelimeleri çıkartmak."
custom_text_list= custom_text.split()
filtered_custom_text_tr = [word for word in custom_text_list if word.lower() not in custom_tr_stop_words] # manuel stopwords olmayan kelimeleri filtrele
print(f"Original: {custom_text}")
print(f"Filtered: {filtered_custom_text_tr}")
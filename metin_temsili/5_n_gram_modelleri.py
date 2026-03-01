"""
Verilen örnek cümleler üzerinden n-gram (unigram,bigram,trigram) analizi gerçekleştirmek
Adımlar:
    -Örnek belgeler tanımla
    -Countvectorizer kullanarak unigram, bigram ve trigram modelleri oluştur
    - her bir model için özellik (kelime/kelime grubu ) listesi çıkart ve ekrana yazdır

pip install scikit-learn
"""
from sklearn.feature_extraction.text import CountVectorizer

# Örnek belgeler
belgeler = ["Bu çalışma bir n-gram çalışmasıdır.", "Bu çalışma doğal dil işleme çalışmasıdır."]

# Unigram modeli oluştur
unigram_model = CountVectorizer(ngram_range=(1, 1))

#bigram
bigram_model = CountVectorizer(ngram_range=(2, 2))

#trigram
trigram_model = CountVectorizer(ngram_range=(3, 3))

#Unigram analizi

x_unigram=unigram_model.fit_transform(belgeler) #sayısal veriye dönüştürme
unigram_ozellikler=unigram_model.get_feature_names_out() #özellik isimlerini alma-kelime listesi

x_bigram=bigram_model.fit_transform(belgeler)
bigram_ozellikler=bigram_model.get_feature_names_out()

x_trigram=trigram_model.fit_transform(belgeler)
trigram_ozellikler=trigram_model.get_feature_names_out()

print(f"Unigram Özellikler: {unigram_ozellikler}")
print(f"Bigram Özellikler: {bigram_ozellikler}")
print(f"Trigram Özellikler: {trigram_ozellikler}")
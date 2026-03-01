"""
Kök ve gövde (lemma) bulma
stemming : porter stemmer
lemmatization : word net lemmatizer
 ikisi de nltk kütüphanesinde var

"""

import nltk
nltk.download("wordnet") #lemma bulmak için wordnet kütüphanesini indiriyoruz
nltk.download("omw-1.4") #wordnet için ek dil desteği

#stemming
from nltk.stem import PorterStemmer # İngilizce için popüler stemmer algoritması
stemmer = PorterStemmer() #porter stemmer nesnesi oluşturuyoruz
words_stem=["playing","played","plays","happier","happily","studying","studies"] #örnek kelimeler

stems=[stemmer.stem(w)for w in words_stem] #her kelime için kök bulma işlemi
print(f"Original: {words_stem}")
print(f"Stemmed: {stems}")

#lemmatization
from nltk.stem import WordNetLemmatizer #lemmatization için wordnet lemmatizer
lemmatizer = WordNetLemmatizer() #lemmatizer nesnesi oluşturuyoruz
words_lemma=["running","ran","gone","better","children"] #örnek kelimeler

lemmas=[lemmatizer.lemmatize(w) for w in words_lemma] #her kelime için lemma bulma işlemi
print(f"Original: {words_lemma}")
print(f"Lemmatized: {lemmas}")
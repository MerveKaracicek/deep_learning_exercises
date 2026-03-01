"""
Amaç: SMS spam collection dataset üzerinden "spam" ve "ham" (normal mesaj) sınıfladırma yapalım.
-Bu problme bir binary classification problemidir : decision tree algoritması ile çözüm

ADIMLAR:
- Gerekli kütüphaneleri yükleyelim
- veri setini yükle
- metin ön işleme (temizlik+lower+stop word+lematization)
- feature extraction : bag of words (CountVectorizer)
- ml model eğitimi
-evaluation yani değerlendirme (test) başarı metrikleri: confusion matrix, accuracy

Kütüphaneler:
pip install pandas scikit-learn nltk
"""
import pandas as pd #veri okuma ve işlemi
import nltk #metin işleme
import re # metin temizleme
from nltk.corpus import stopwords #stop wordler
from nltk.stem import WordNetLemmatizer # lemmatization yani kök bulma

from sklearn.model_selection import train_test_split #veri bölme
from sklearn.feature_extraction.text import CountVectorizer #bag of words
from sklearn.tree import DecisionTreeClassifier #decision tree algoritması
from sklearn.metrics import confusion_matrix #başarı ölçümü

#Veri seti yükleme
df = pd.read_csv("sms_spam.csv",encoding="latin-1")
print(df.head())

df.columns=["label","text"] #kolon isimleri

#metin ön işleme (temizlik,lower, stop word, lemmatization)
#gerekli nltk kaynaklarını indirme
nltk.download("stopwords")
nltk.download("wordnet") #lemmatization için gerekli
nltk.download("omw-1.4") #farklı diller desteği

#lemmatizer oluştur
lemmatizer = WordNetLemmatizer()

#temizlenmiş veri listesi
clean_texts = []

for msg in df["text"]:
    temp = re.sub("[^a-zA-Z]", " ", msg) #harf olmayan karakterleri çıkart
    temp = temp.lower() #küçük harfe çevir
    temp = temp.split() #kelimelere ayır

    #stop wordleri çıkar ve lemmatization yap
    temp = [word for word in temp if word not in stopwords.words("english")]

    #lemma
    temp = [lemmatizer.lemmatize(word) for word in temp]

    #kelimeleri tekrar birleştir
    temp=" ".join(temp)
    clean_texts.append(temp)

df["clean_text"]=clean_texts #temizlenmiş metinleri yeni bir kolona ekle
print(df.head())

#eğitim ve test verisi oluşturma
X = df["clean_text"] #bağımsız değişken
y = df["label"] #hedef değişken (spam veya ham)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")

#feature extraction : bag of words
cv=CountVectorizer()  # metinleri sayısal vektörlere dönüştürmek için CountVectorizer kullanıyoruz. Bu, her kelimenin metinde kaç kez geçtiğini sayar ve bu sayıları bir vektör olarak temsil eder. Bu vektörler, makine öğrenmesi modelleri tarafından işlenebilir hale gelir.
X_train_cv = cv.fit_transform(X_train) #eğitim verisini dönüştür. Sözlük oluşturma sadece train verisiyle yapılır o yüzden fit burada
X_test_cv = cv.transform(X_test) #test verisini dönüştür

#ml model eğitimi
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train_cv, y_train) #modeli eğit

#model değerlendirme
y_pred = dt_model.predict(X_test_cv) #test verisiyle tahmin yap

#confusion matrix hesapla
cm = confusion_matrix(y_test, y_pred)
print(cm)
accuracy= 100 * (cm.trace() / cm.sum()) #doğru tahminlerin toplam tahmine oranı
print(accuracy)

#NOT: Neural network → “yavaş yavaş öğrenir”, bu yüzden epoch lazım , Decision Tree → “tek seferde öğrenir”, epoch’a gerek yok
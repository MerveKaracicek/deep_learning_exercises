"""
Amaç:
-RNN kullanarak duygu analizi gerçekleştirmek.
-Sınıflandırma problemi çözeceğiz : restoran yorumları -->etiket:  pozitif - negatif
!!!Metin → Sayı → Anlam çıkar → Karar ver (pozitif / negatif)

-ADIMLAR:
 -gerekli kütüphaneleri içe aktar (tensorflow or pytorch)
 -restoran yorumları veri seti oluştur. (gemini ile veri üretme)
 -metin ön işleme (tokenization,padding,etiket kodlama(label encoding) , train-test split)
 - embedding (word2vec) sayısal vektörler oluşturma
 -RNN modeli oluşturma (embedding--> simpleRNN --> Dense layer)
 - modelin derlenmesi ve eğitimi
 -test seti üzerinde modelin değerlendirilmesi
 -user test (yeni cümlelerin sınıflandırılması için fonksiyon tanımlama)

 kuruumlar:
 pip install numpy pandas scikit-learn gensim tensorflow keras keras_preprocessing
"""
import numpy as np #sayısal işlemler
import pandas as pd # dataframe yapısı,veri okuma vb.

import tensorflow as tf #derin öğrenme alt yapısı , model eğitimi
from tensorflow.keras.models import Sequential #katmanları sırayla eklemek için
from tensorflow.keras.layers import SimpleRNN, Dense,Embedding
from tensorflow.keras.preprocessing.text import Tokenizer #her kelimeye sayısal bir değer atar.

from tensorflow.keras.preprocessing.sequence import pad_sequences # sayısal değerli cümlelerdeki boş kelimeleri 0 ile doldurur.

from gensim.models import Word2Vec

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

#VERİ SETİ
reviews_data = {
    "text": [
        "Yemekler harikaydı, her şey çok lezzetliydi.",
        "Garson çok ilgisizdi, siparişimi unuttular.",
        "Servis çok hızlıydı ve çalışanlar güler yüzlüydü.",
        "Yemekler soğuk geldi ve tadı hiç güzel değildi.",
        "Mekan çok temiz ve ferah, tekrar gelirim.",
        "Fiyatlar çok pahalı ve porsiyonlar küçüktü.",
        "Tatlılar gerçekten mükemmeldi.",
        "Siparişim çok geç geldi ve yanlış getirilmişti.",
        "Çalışanlar çok ilgiliydi, kendimizi özel hissettik.",
        "Mutfaktan gelen kokular bile rahatsız ediciydi.",
        "Yemekler taze ve oldukça doyurucuydu.",
        "Masalar kirliydi ve ortam bakımsızdı.",
        "Sunum çok özenliydi, lezzet de harikaydı.",
        "Garsonlar kaba davrandı ve ilgilenmediler.",
        "Fiyat performans açısından çok başarılı.",
        "Yemeklerin tadı beklediğimden çok kötüydü.",
        "Mekan çok şık ve ambiyansı güzeldi.",
        "Servis inanılmaz yavaştı, çok bekledik.",
        "Menüdeki çeşitlilik çok hoşuma gitti.",
        "Sipariş ettiğim yemek bayattı.",
        "Personel çok nazikti ve yardımcı oldu.",
        "İçecekler sıcak geldi ve değiştirmediler.",
        "Her şey tam istediğimiz gibiydi.",
        "Rezervasyonumuz olmasına rağmen bekletildik.",
        "Lezzet açısından beklentimin üzerindeydi.",
        "Garsonlar masaya hiç uğramadı.",
        "Yemekler ev yemeği tadındaydı, çok beğendim.",
        "Tuvaletler çok pisti, hijyen yoktu.",
        "Çok keyifli bir akşam geçirdik.",
        "Yemeklerin tuzu çok fazlaydı.",
        "Servis kalitesi gerçekten üst seviyedeydi.",
        "Siparişler karıştı ve özür bile dilemediler.",
        "Çalışanlar samimi ve güler yüzlüydü.",
        "Mekan çok gürültülüydü, rahatsız ediciydi.",
        "Yemekler tam kıvamındaydı, çok lezzetliydi.",
        "Fiyatlar kaliteye göre çok yüksekti.",
        "Sunum ve lezzet açısından çok başarılıydı.",
        "Yemekler yağlı ve mide bulandırıcıydı.",
        "Gerçekten tekrar gelmek isteyeceğim bir yer.",
        "Servis çok düzensizdi ve ilgilenmediler.",
        "Tatlar çok dengeliydi, aşırı değildi.",
        "Sipariş verdiğimiz yemek kalmamıştı.",
        "Her şey çok profesyonelceydi.",
        "Yemekler yanmıştı ve yenmeyecek haldeydi.",
        "Mekan çok sıcak ve rahatsız ediciydi.",
        "Personel çok yardımcı oldu, teşekkür ederiz.",
        "Yemekler çok geç geldi ve soğuktu.",
        "Lezzet ve servis açısından çok memnun kaldık.",
        "Hayatımda yediğim en kötü yemekti.",
        "Fiyatlar uygun, yemekler lezzetli ve servis hızlıydı."
    ],
    "label": [
        "positive","negative","positive","negative","positive","negative",
        "positive","negative","positive","negative","positive","negative",
        "positive","negative","positive","negative","positive","negative",
        "positive","negative","positive","negative","positive","negative",
        "positive","negative","positive","negative","positive","negative",
        "positive","negative","positive","negative","positive","negative",
        "positive","negative","positive","negative","positive","negative",
        "positive","negative","negative","positive","negative","positive","negative",
        "positive"
    ]
}

#dataframe çevirme
df= pd.DataFrame(reviews_data)
print(df.head())

#metin ön işleme
#tokenization

tokenizer= Tokenizer() #kelimeleri sayısal indekslere çeviren yapı yani her kelimeye bir sayı atar
tokenizer.fit_on_texts(df["text"]) #kelime sözlüğü oluştur    yemekler, çok, lezzetli, servis, kötü
text_sequences = tokenizer.texts_to_sequences(df["text"]) #yorumları sayı dizisine çevir
word_index= tokenizer.word_index #sözlük : kelime--> index
#fit_on_texts kelimeleri öğrenir,Her kelimeye arka planda bir sayı (index) atar.Bu atamalar tokenizer.word_index içine yazılır

#padding işlemi: max cümle uzunluğu belirle-kısaysa 0 ile doldur
max_sequence= max(len(seq) for seq in text_sequences)
X= pad_sequences(text_sequences,maxlen=max_sequence) #Tüm cümleleri aynı uzunluğa getir. Boş yerlere 0 koy
print(f"Giriş verisinin boyutu :{X.shape}") #(50,8) 50 yorum hepsinin uzunluğu 8
print(X)

#Label Encoding
label_encoder=LabelEncoder()
y= label_encoder.fit_transform(df["label"]) #positive=1 , negative=0 yani etiketleri sayısallaştırdı.

#train test split
X_train,X_test , y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42) #random state rastgele işlemlerin her çalıştırmada aynı sonucu vermesini sağlar

#embedding
sentences = [text.split() for text in df["text"]]

#word2vec modelini eğit

word2vec_model = Word2Vec(sentences,vector_size=50,window=5,min_count=1)

embedding_dim = 50 # her kelime 50 boyutlu bir vektör ile temsil edilir.

#embedding matrisi
embedding_matrix =np.zeros((len(word_index) +1,embedding_dim))  #np.zeros 0'lardan oluşan boş bir matris üretir.Burada word_index +1 diyerek satırlarımızı yani kelime sayısını yazıyoruz,her kelime 50 değerli vektörden oluştuğu için de sütun kısmına embedding_dim yazdık yani 50. +1 yazma sebebimiz ise word_indexteki indeksler 1 ile başlar ama matrisin indeksi 0 ile başlar.O yüzden hata çıkmasın diye +1 ekledik.
for word ,idx in word_index.items():  #Burada boş matrisi vektör değerlerimizle dolduruyoruz.
    if word in word2vec_model.wv:
        embedding_matrix[idx]=word2vec_model.wv[word]

#Tokenizer kullanma sebebimiz model sabit ve düzenli bir veri girişi ister. Tokenizer = düzen Word2Vec = anlam Model ikisinin birlikte çalışmasını ister.

#Model oluşturma
#Sequential katmanları üst üste ekleyeceğim demek
#pipeline :   Embedding-->RNN-->Dense
model=Sequential()
#embedding katmanı : görevi kelimeyi anlamlı sayıya çevirmek
model.add(Embedding(input_dim=len(word_index)+1, # toplam kaç farklı kelime indeksi var
                    output_dim=embedding_dim,    #embedding boyutu,her kelime 50 boyutlu vektör
                    weights=[embedding_matrix],  #önceden eğitilmiş word2vec embedding matrisi
                    input_length=max_sequence,   #cümle uzunluğu
                    trainable=False))            #embedding ağırlıkları sabit,burada da embedding yapılabilir.

#RNN katmanı  --> unit: gizli katman sayısı-RNN’in hafıza boyutu-Her zaman adımında: 50 boyutlu gizli durum (hidden state) , False--> sadece son çıktıyı return eder
model.add(SimpleRNN(units=50,return_sequences=False)) #bu katmanın çıktısı her cümle için bir adet 50 değerden oluşan vektör.Yani cümlenin özeti gibi düşün. Önceden her kelime için 50 değerli bir vektör vardı.

#output katmanı
model.add(Dense(1,activation="sigmoid")) #Bu anlamı kullanarak karar verir. sigmoid ile 0-1 arası değer üretir. 1 parametresi de sadece bir adet çıktı üreteceğimizi belirtiriz. Yani tek sayıya indirgeriz.

#BU KISMIN ÖZETİ:
"""
Katman	    Ne Yapıyor
Tokenizer	Kelimeyi numaraya çevirir
Embedding	Numarayı anlamlı vektöre çevirir
RNN	        Cümlenin genel anlamını çıkarır
Dense	    Pozitif mi negatif mi karar verir"""

#compile
model.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy"])  #adam: hataları azaltmak için akıllı bir güncelleme yöntemi , loss = Tahmin edilen olasılık ile gerçek etiket arasındaki fark(sınıflandırma problemi olduğu için binary_crossentropy) , metrics: performans nasıl gösterilecek: accuracy yani doğruluk

#training
model.fit(
    X_train,y_train,
    epochs = 10, #eğitim tekrar sayısı yani Tüm eğitim verisini 1 kere görmek = 1 epoch
    batch_size=2, #mini batch boyutu -- Model verileri kaçlı gruplar halinde işleyecek? -- her epoch içinde kaç kez ağırlık güncellenecek? 40 veri varsa 40/2 =20 kez  --- batch kullanma sebebi aynı anda tüm veriyi vermek RAM'i zorlar ve yavaş çalışır.
    validation_data= (X_test,y_test) #test seti ile doğrulama -- Validation data, modelin ezber yapıp yapmadığını anlama aracıdır.Train iyi, validation kötü → model yalan söylüyor Train ≈ validation → model doğruyu öğrenmiş
)

#değerlendirme
test_loss , test_accuracy = model.evaluate(X_test,y_test)
print(f"Test loss : {test_loss}")
print(f"Test accuracy: {test_accuracy}")

#yeni cümlelerin sınıflandırması için fonksiyon
def classify_sentence(sentence):
    """
    yeni cümleyi alır,işleme sokar ve model ile sınıflandırmaya çalışır.
    """
    seq=tokenizer.texts_to_sequences([sentence]) #cümleyi sayısal diziye çevirir
    padded_seq= pad_sequences(seq,maxlen=max_sequence) #uzunluğu normalize eder

    prediction=model.predict(padded_seq) #modelden olasılık al
    prediced_class=(prediction>0.5).astype(int) #0.5 üstü pozitif etiket alır yani integer olduğu için 1 veya 0 alacak -- pozitif-negatif kararı

    label="positive" if prediced_class[0][0]==1 else "negative"   #model çıktısı (batch_size, çıktı_sayısı) o yüzden [0][0]
    return label

new_sentence ="Yemekler çok kötüydü"
result=classify_sentence(new_sentence)
print(result)

#not: veri setinden daha uzun bir cümle verirsen baştan ya da sondan kelime kesilir.duygu sonda olduğu için de genelde baştan kesilir.truncating='pre'-->default. değiştirmek istersen pad_sequences fonksiyonuna yaz.DİKKAT: HEM EĞİTİM VERİSİNDE HEM DE YENİ CÜMLE SINIFLANDIRIRKEN BU AYAR AYNI OLMALIDIR!!!
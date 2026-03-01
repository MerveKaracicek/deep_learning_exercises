"""
Amaç: IMDB film yorumları veri seti üzerinden gru tabanlı bir duygu analizi yani sentiment classification modeli.
Adımlar:
- Gerekli kütüphanelerin import edilmesi
-IMDB veri seti yükle
-padding işlemi
-GRU tabanlı model kurulması
-Modelin derlenmesi ve eğitilmesi
- Test seti üzerinden değerlendirme- evaluation adımı
- Yeni yorum tahmini için bir fonksiyon
Kurulunlar
pip install numpy pandas tensorflow keras
"""

#import libraries
import numpy as np
from tensorflow.keras.datasets import imdb # veri setini bu şekilde de hazır verileri kullanabiliriz.İlla kaggle gerek yok
from tensorflow.keras.preprocessing.sequence import pad_sequences #padding
from tensorflow.keras.models import Sequential #model kurmak için
from tensorflow.keras.layers import Embedding, GRU, Dense  #katmanlar

#veri seti yükleme
#imdb veri setinde en sık geçen 10.000 adet kelime kullanılsın.
num_words=10000 #sözlükte tutulacak kelime sayısı yani en sık geçen 10.000 kelime ile işlem yapıyoruz,bu sözlüğün dışındaysa unknown değer atanır
max_sequence_length = 200 #her yorumu 200 kelime ile sabitle

# X_train ve X_test = yorumlar    ------- y_train ve y_test = etiketler (0-negatif,1-pozitif)

(X_train,y_train),(X_test,y_test)=imdb.load_data(num_words=num_words)  #not: train ve test boyutu 25000 olacak şekilde önceden ayarlanmış
"""imdb.load_data
Dataseti indirir
Önceden belirlenmiş train/test ayrımını yükler
Kelimeleri indexe çevirir
Sadece en sık 10.000 kelimeyi tutar"""

print(f"Train boyutu:{len(X_train)}, Test boyutu: {len(X_test)}")

#padding
X_train_padded =pad_sequences(X_train,maxlen=max_sequence_length)
X_test_padded = pad_sequences(X_test,maxlen=max_sequence_length)

print(f"X train şekli : {X_train_padded.shape}")
print(f"X test şekli : {X_test_padded.shape}")

"""
X train şekli : (25000, 200)
X test şekli : (25000, 200)
"""

#model oluşturma

embedding_dim =100 #her kelime 100 boyutlu vektör ile temsil edilecek

model=Sequential()

#Embedding layer
#input_dim : sözlükteki kelime sayısı
#output_dim : her kelime için vektör boyutu
#input_length: her yorumun uzunluğu
model.add(Embedding(input_dim=num_words,output_dim=embedding_dim,input_length=max_sequence_length))

#gru layer:
#Units=64 , gru hücrelerinin gizli durum boyutu   200x100 bilgiyi 64 sayılık bir vektöre sıkıştırıyor.units=64 demek, model her yorumu 64 boyutlu bir anlam vektörüne dönüştürür demektir.
#return_sequences = False : sadece son çıktıyı döndür
model.add(GRU(units=64,return_sequences=False))

#output layer
#dense(1)--> binary classification

model.add(Dense(1,activation="sigmoid"))

#model derleme(compile)

model.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy"])
print(model.summary())

#model trainig
history = model.fit(X_train_padded,y_train,epochs=3,batch_size=128,validation_split=0.2,verbose=1)

#model değerlendirme:
loss,accuracy = model.evaluate(X_test_padded,y_test,verbose=1)
print(f"Test loss: {loss:.4f}")
print(f"Test accuracy: {accuracy:.4f}")


#yeni cümle tahmini
#imdb dataset sayısal index kullandığı için doğrudan kelimeler ile test edemiyoruz.
#bunun için word_index alıp index_to_word ile mapping yapmak lazım

word_index=imdb.get_word_index() #kelime--> index sözlüüğü
#indeksleri kelimeye dönüştürme için ters mapping
index_to_word = {v+3:k for k,v in word_index.items()}           #index_to_word = {}
                                                               #for k, v in word_index.items():
                                                                    #index_to_word[v + 3] = k
index_to_word[0]="<PAD>"  #padding
index_to_word[1]="<START>" #cümle başlangıcı
index_to_word[2]="<UNK>"   #bilinmeyen cümle

def decode_review(encoded_review):
    """
    sayısal yorumu tekrar kelimelere çevirir
    """
    return " ".join([index_to_word.get(i,"?") for i in encoded_review])

def classify_review(review_sequence):
    """
    sayısal imdb yorumunu sınıflandırır
    """
    padded=pad_sequences([review_sequence],maxlen=max_sequence_length)
    prob=model.predict(padded)[0][0]
    label="positive" if prob>0.5 else "negative"
    return label,prob

decoded= decode_review(X_test[0])
print(decoded)
pred_label,prob = classify_review(X_test[0])
print(f"Tahmin: {pred_label}, olasılık:{prob}")

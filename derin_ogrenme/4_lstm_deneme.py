"""
Amaç: LSTM tabanlı bir dil modeli ile metin üretimi (text generation) gerçekleştirme
Eğitim verisi olarak gemini ile oluşturulmuş türkçe günlük ifadeler ve cümleler oluştur.
model verilen bir başlangıç kelimesinden yeni kelimeler ya da cümleler üretir.

Adımlar:
- Eğitim verisinin hazırlanması - gemini ile üretilmiş günlük türkçe cümleler
- Tokenization : kelimeleri sayısal vektörlere çevir
- N-gram dizileri oluştur: dil modeli için girdi ve çıktı çiftleri hazırlama
- padding : Tüm dizileri aynı uzunluğa getirme
- LSTM tabanlı modelin kurulması
-Modelin eğitilmesi
- Yeni metin üretimi için fonksiyon yazılması
pip install numpy tensorflow keras"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding,LSTM,Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

#Eğitim verisi
with open("data/turkce_roman_1000_cumle.txt","r",encoding="utf-8") as f:
    text=f.read().splitlines()

#preprocessing
#tokenizer
tokenizer=Tokenizer()
tokenizer.fit_on_texts(text)  #sözlük oluşturur
total_words=len(tokenizer.word_index)+1

#N-gram diziler
input_seq=[]

for t in text:
    token_list=tokenizer.texts_to_sequences([t])[0]
    for i in range(1,len(token_list)):
        n_gram_sequences= token_list[:i+1]
        input_seq.append(n_gram_sequences)

#en uzun dizi belirleme ve padding
max_sequence_length= max(len(x) for x in input_seq)
input_seq=pad_sequences(input_seq,maxlen=max_sequence_length,padding="pre")

#girdi ve hedef belirleme
X=input_seq[:,:-1]
y=input_seq[:,-1]

#one-hot encoding
y=tf.keras.utils.to_categorical(y,num_classes=total_words)

#model kurulumu
model=Sequential()
model.add(Embedding(total_words,100,input_length=X.shape[1]))
model.add(LSTM(100,return_sequences=False))
model.add(Dense(total_words,activation="softmax"))

model.compile(optimizer="adam",loss="categorical_crossentropy",metrics=["accuracy"])

#model eğitimi
model.fit(X,y,epochs=20,verbose=1)


#metin üretimi
def generate_text(seed_text,next_word):  #seed text-- başlangıç metni, next_word-- kaç kelime ekleyecek
    for _ in range(next_word):  # kaçıncı tur olduğu önemsiz o yüzden alt çizgi
        #girdi metnini sayısal verilere dönüştürür.
        token_list=tokenizer.texts_to_sequences([seed_text])[0]
        #padding yani uzunluk sabitleme
        token_list=pad_sequences([token_list],maxlen=max_sequence_length-1,padding="pre") #-1 olmasının sebebi modele girdiyi de öyle verdik

        #modelden olasılık dağılımını al yani tahmin yap
        predicted_prob=model.predict(token_list,verbose=0)

        #en yüksek olasılığa sahip kelime indeksi bul
        predicted_word_index= np.argmax(predicted_prob,axis=-1)  #np.argmax en büyük değerin indeksini verir , axis=-1: Son boyutta işlem yap

        #indeksi kelimeye çevir
        predicted_word = tokenizer.index_word[predicted_word_index[0]]

        #kelimeyi metne ekle
        seed_text=seed_text + " " + predicted_word
    return seed_text


seed_text="Bugün hava"
print(generate_text(seed_text,6))
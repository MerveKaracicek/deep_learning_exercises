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
pip install numpy tensorflow keras
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding,LSTM,Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

#Eğitim veri setinin oluşturulması:
texts = [
    "Sabah erken kalkıp kahvaltı hazırladım.",
    "Otobüs durağında biraz beklemek zorunda kaldım.",
    "Bugün işte yoğun bir gün geçirdim.",
    "Kahvemi alıp pencere kenarında oturdum.",
    "Akşam yemeği için makarna pişirdim.",
    "Telefonumun şarjı gün içinde hızla bitti.",
    "Yağmur başlayınca şemsiyemi açtım.",
    "Markete gidip birkaç eksik aldım.",
    "Müzik dinlerken ders çalıştım.",
    "Arkadaşımla uzun bir telefon konuşması yaptım.",
    "Sabah spora gitmek beni iyi hissettirdi.",
    "Bilgisayar başında saatlerin nasıl geçtiğini fark etmedim.",
    "Bugün trafikte biraz zaman kaybettim.",
    "Öğle yemeğinde salata yemeyi tercih ettim.",
    "Yeni bir diziye başladım.",
    "Akşam yürüyüşü yapmak bana iyi geldi.",
    "E-postalarımı kontrol edip cevapladım.",
    "Evde temizlik yaparak günü geçirdim.",
    "Kitapçıya uğrayıp yeni bir kitap aldım.",
    "Hava serin olduğu için mont giydim.",
    "Sabah alarmı çalınca uyanmak zor geldi.",
    "Toplu taşımada müzik dinledim.",
    "Bugün kendime zaman ayırdım.",
    "Notlarımı düzenleyip eksikleri tamamladım.",
    "Akşam çay demleyip dinlendim.",
    "Telefonuma gelen bildirimleri kapattım.",
    "Yeni bir tarif denemek istedim.",
    "Gün içinde bol su içmeye çalıştım.",
    "Bilgisayarımı güncelledim.",
    "Arkadaşlarımla mesajlaştım.",
    "Bugün biraz erken uyumayı planlıyorum.",
    "Sabah güneşli bir havaya uyandım.",
    "Çalışma masamı toparladım.",
    "Kulaklıkla podcast dinledim.",
    "Ödevlerimi zamanında bitirdim.",
    "Akşam dışarı çıkmak istemedim.",
    "Kısa bir mola verip dinlendim.",
    "Bugün kendimi enerjik hissettim.",
    "Markette sıra biraz uzundu.",
    "Yeni bir uygulama indirdim.",
    "Bilgisayarımda dosyaları düzenledim.",
    "Öğleden sonra kahve içtim.",
    "Günlük planımı gözden geçirdim.",
    "Yağmur sesi hoşuma gitti.",
    "Evde sessiz bir gün geçirdim.",
    "Bugün yapılacaklar listesi hazırladım.",
    "Kısa bir uyku bana iyi geldi.",
    "Akşam haberleri izledim.",
    "Telefonla fotoğraf çektim.",
    "Yemekten sonra bulaşıkları yıkadım.",
    "Bugün yeni şeyler öğrenmeye çalıştım.",
    "Sabah yürüyüşe çıkamadım.",
    "Bilgisayarda kod yazdım.",
    "Dışarıda hava biraz rüzgarlıydı.",
    "Arkadaşımla buluşmayı erteledik.",
    "Akşam film izlemeyi seçtim.",
    "Gün içinde notlar aldım.",
    "Telefonumu sessize aldım.",
    "Bugün evden çalıştım.",
    "Kısa mesajlara cevap verdim.",
    "Akşam yemeğini geç yedim.",
    "Sabah kahvemi içmeden ayılamadım.",
    "Yeni bir şarkı keşfettim.",
    "Dosyalarımı yedekledim.",
    "Bugün biraz yorgun hissettim.",
    "Dışarı çıkmadan önce kapıyı kilitledim.",
    "Akşamüstü atıştırmalık yedim.",
    "Bilgisayar ekranına uzun süre baktım.",
    "Gün içinde yürüyüş yaptım.",
    "Arkadaşım bana sürpriz yaptı.",
    "Bugün hava kapalıydı.",
    "Sabah erken işe gittim.",
    "Akşam evde kaldım.",
    "Yeni bir defter almaya karar verdim.",
    "Telefonumda gereksiz uygulamaları sildim.",
    "Bugün planlarım değişti.",
    "Kısa bir toplantıya katıldım.",
    "Akşam çorba içtim.",
    "Sabah pencereleri açtım.",
    "Bilgisayarım biraz yavaşladı.",
    "Gün sonunda kendimi ödüllendirdim.",
    "Yeni bir hedef belirledim.",
    "Bugün sakin bir gündü.",
    "Akşam erken uyudum.",
    "Sabah kendimi daha dinç hissettim.",
    "Günlük işlerimi sırayla hallettim.",
    "Akşam ışıkları kapatıp dinlendim.",
    "Bugün genel olarak verimli geçti.",
    "Kendime sıcak bir çay hazırladım.",
    "Gün bitmeden yapılacakları tamamladım.",
]

#preprocessing
# Her kelimeyi benzersiz bir indekse atar
tokenizer = Tokenizer()
tokenizer.fit_on_texts(texts)
total_words= len(tokenizer.word_index) + 1

# N gram dizileri oluştur
#Örn: "Bugün hava çok güzel" -> input: "bugün hava " --> hedef : "çok ",
# input : "hava çok"  --> hedef: güzel

input_seq = []
for text in texts:
    token_list = tokenizer.texts_to_sequences([text])[0] #cümleyi sayısal indekslere çevir, Neden [0] kullanılıyor? Çünkü çıktı liste içinde liste şeklindedir: [[1, 2, 3, 4, 5]] gibi
    for i in range(1,len(token_list)):  #1'den başlama sebebi en az 2 kelimeye ihtiyaç var tahmin için
        n_gram_sequences = token_list[:i + 1]  #Her cümleden artan uzunlukta kelime dizileri üretir ve modelin "bir sonraki kelimeyi tahmin etmeyi" öğrenmesini sağlar.
        input_seq.append(n_gram_sequences)

"""öRNEK: [3, 7, 12, 5]  --- Bugün hava çok güzel
input_seq = [
    [3, 7], bugün hava
    [3, 7, 12], bugün hava çok
    [3, 7, 12, 5], bugün hava çok güzel
    ...
]"""

#eN UZUN DİZİ UZUNLUĞU
max_sequence_length=max(len(x) for x in input_seq)

#padding
input_seq = pad_sequences(input_seq,maxlen=max_sequence_length,padding="pre")  #pre olunca 0ları öne ekler

#girdi (x) ve hedef (y) belirleme
X=input_seq[:,:-1] #tüm satırlar ve son kelimeler hariç olacağı için sütun-1 yaptık.
y= input_seq[:,-1] #tüm satırların son kelimesini al. çıktı: [7,12,5] gibi bir liste

#one-hat encoding : bu işlemde doğru cevabın değeri 1 kalanı 0 olduğu vektöre dönüştürüyoruz.Yani y listesindeki her bir elemanı vektörlere çeviriyoruz.Örnek: [0,0,0,0,0,0,0,1,0,0,0...] -- bu 7'yi temsil eden vektör.Her y değeri için uygula.
y=tf.keras.utils.to_categorical(y,num_classes=total_words)  #num_classes dememizin sebebi her vektörün eşit uzunlukta olmas ve bu uzunluğun kelime sayısına eşit olması gerekir. #to_categorical fonksiyonu y listesini one hot listesine dönüştürür.

#Model kurulumu
#Embedding katmanı
#total_words=kelime sayısı
#50 = embedding boyutu
#input length =giriş dizisi boyutu
model =Sequential()
model.add(Embedding(total_words,50,input_length=X.shape[1]))
 #shape çıktısı : (sample,sequence_length)
 # total words= sözlük boyutu , input_length= cümle uzunluğu

#100= gizli nöron sayısı yani modelin hafıza kapasitesi
model.add(LSTM(100,return_sequences=False))

model.add(Dense(total_words,activation="softmax")) #Bir sonraki kelime tahmini yaptığı için çok seçenekli o yüzden toplam kellime sayısını veriyoruz ve softmax bu çıktıları olasılığa çevirir ve tüm olasılıklar toplamı 1 olur.

#modeli derle
model.compile(optimizer="adam",loss="categorical_crossentropy",metrics=["accuracy"]) #categorical crossentropy olmasının sebebi birçok çıktımızın olabilmesinden kaynaklı.

#training
model.fit(X,y,epochs=100,verbose=1)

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


seed_text="Yarın çok"
print(generate_text(seed_text,7))
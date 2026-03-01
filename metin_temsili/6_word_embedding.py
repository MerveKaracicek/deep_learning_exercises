"""
Küçük bir veri seti üzerinde Word embedding (kelime gömme) ve PCA ile görselleştirme örneği.
-word2vec : google tarafından geliştirilen bir kelime gömme tekniği.
-fasttext : Facebook tarafından geliştirilen bir kelime gömme tekniği.

Adımlar:
    -Örnek cümle veri seti oluşturma
    -preprocessing : cümleleri tokenlara çevirme
    -word2vec ve fasttext modellerini eğitme
    -her iki modelden elde edilen vektörleri pca(principle component analysis) analizi ile 3 boyuta indirgeme
    -3 boyutlu görselleştirme

Not: PCA, yüksek boyutlu verileri daha düşük boyutlara indirgemek için kullanılan bir tekniktir. Bu sayede verilerin görselleştirilmesi ve analizi daha kolay hale gelir.

pip install pandas matplotlib scikit-learn gensim
"""
import pandas as pd
import matplotlib.pyplot as plt #veri görselleştirme kütüphanesi
from sklearn.decomposition import PCA # boyut indirgeme kütüphanesi
from gensim.models import Word2Vec, FastText #word embedding modelleri
from gensim.utils import simple_preprocess #metin ön işleme kütüphanesi

# Örnek veri seti oluştur
cümleler = ["Köpek çok tatlı bir hayvandır.",
            "Köpekler evcil hayvanlardır.",
            "Kediler genellikle bağımsız hareket etmeyi severler.",
            "Köpekler sadık ve dost canlısı hayvanlardır.",
            "Hayvanlar insanlar için iyi arkadaşlardır.",
            "Türkiye'nin başkenti Ankara 'dır.",
            "Türkiyede Ankara ve Gaziantep'in yemekleri çok güzel."
            ]
# Cümleleri tokenize et (küçük harf ve noktalama işaretleri otomatik arındırır )
tokenize_cumleler = [simple_preprocess(c) for c in cümleler]
print(tokenize_cumleler)

#word2vec modeli
word2vec_model = Word2Vec(sentences=tokenize_cumleler,vector_size=50,window=5,min_count=1,sg=0)
#vektor size : her kelime 50 değerden oluşan bir vektörle temsil edilecek
# window: bir kelimenin çevresindeki kaç kelimeye bakılacağını belirler
# min_count: kelimenin kaç kez geçmesi gerektiğini belirler
# sg: 0 ise CBOW, 1 ise Skip-gram modelini kullanır , küçük veri için CBOW daha iyi sonuç verir

#fasttext modeli
fasttext_model =FastText(sentences=tokenize_cumleler,vector_size=50,window=5,min_count=1,sg=0)

#pca ile görselleştirme
def plot_word_embeddings(model,baslik):

#modelin kelime vektörlerini alma
    kelime_vektor = model.wv  #model.wv ile kelime vektörlerine erişilir,sözlük gibi

    #ilk 1000 kelimeyi al
    kelimeler=list(kelime_vektor.index_to_key)[:1000]
    vektorler= [kelime_vektor[w] for w in kelimeler]

    #PCA indirgeme
    pca=PCA(n_components=3) #3 boyuta indirgeme
    indirgenmis_vektorler=pca.fit_transform(vektorler)

    #3d görselleştirme
    figure = plt.figure(figsize=(8,6)) #görselleştirme için bir figür oluşturma
    ax=figure.add_subplot(111,projection='3d') #3d bir alt grafik oluşturma

    #noktaları çizdir
    ax.scatter(indirgenmis_vektorler[:,0],indirgenmis_vektorler[:,1],indirgenmis_vektorler[:,2])

    #kelimeleri yanına yaz
    for i,kelime in enumerate(kelimeler):
        ax.text(indirgenmis_vektorler[i,0],indirgenmis_vektorler[i,1],indirgenmis_vektorler[i,2],kelime,fontsize=13)

    ax.set_title(baslik)
    ax.set_xlabel('PCA 1')
    ax.set_ylabel('PCA 2')
    ax.set_zlabel('PCA 3')
    plt.show()

#word2vec görselleştirme
#plot_word_embeddings(word2vec_model,"Word2Vec Kelime Gömme Görselleştirme")
#fasttext görselleştirme
plot_word_embeddings(fasttext_model,"FastText Kelime Gömme Görselleştirme")

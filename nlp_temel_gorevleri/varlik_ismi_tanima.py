"""
AMAÇ:Bir metin içerisindeki özel varlık isimlerini kişiler,organizasyonlar ve yerler vb. şeklinde tespit etmek
-Named Entity Recognition (NER) olarak da bilinir.Bu işlemi spacy kütüphanesi ile gerçekleştireceğiz.

ADIMLAR:
- Gerekli kütüphaneleri yükleyelim
- spacy İngilizce dil modelini yükleyelim
- metin içerisindeki varlık isimlerini tanıyalım
-bulunan varlıkları terminalde print edelim

Kütüphaneler:
pip install pandas spacy
python -m spacy download en_core_web_sm
"""
import pandas as pd #sonuçları tablo halinde göstermek için pandas kütüphanesini kullanacağız
import spacy #ner için nlp kütüphanesi

#spacy İngilizce dil modelini yükleyelim
nlp_model=spacy.load("en_core_web_sm")

#Örnek metin
sample_text= "Alice works at Amazon and lives in London. She visited the British Museum last week."

#metni spacy modeline verelim,tokenization,postagging,ner işlemleri gerçekleşecek otomatik olarak
doc=nlp_model(sample_text)

for entity in doc.ents:
    print(f"Varlık İsmi: {entity.text}, Varlık Türü: {entity.label_}")

#varlıkların lemma bilgisi ile saklanması
entities_list=[(entity.text,entity.label_,entity.lemma_) for entity in doc.ents]

df_entities= pd.DataFrame(entities_list,columns=["Text","Label","Lemma"])
print(df_entities)
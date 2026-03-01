"""
Amaç:
    Temel veri  temizleme adımları:
    - Fazla boşlukların kaldırılması
    - Büyük/küçük harf dönüşümleri
    -Noktalama işaretlerinin kaldırılması
    - Özel karakterlerin kaldırılması
    -Yazım hatalarının düzeltilmesi
    - html etiketlerinin kaldırılması

Kullanılan Kütüphaneler:
 pip install textblob beautifulsoup4
"""

#Fazla boşlukların kaldırılması
raw_text = "Python,     Google      NLP     dersi."
print(raw_text.split())
normalized_text_1 = " ".join(raw_text.split())
print("Fazla boşlukların kaldırılması:\n", normalized_text_1)

#Büyük/küçük harf dönüşümleri
raw_text= "PYTHON,  GooGle NLP"
normalized_text_2 = raw_text.lower() # Tüm harfleri küçültme
print(f"Temizlenmiş metin : {normalized_text_2}")

#Noktalama işaretlerinin kaldırılması
import string
raw_text = "AI Natural-Language-Processing!"
normalized_text_3= raw_text.translate(str.maketrans('', '', string.punctuation)) #Noktalama işaretlerini kaldırma yani boş string ile değiştirme
print("Noktalama işaretlerinin kaldırılması:\n", normalized_text_3)

#Özel karakterlerin kaldırılması % & @ vb : regular expressions yani re kütüphanesi kullanılarak yapılır
import re
raw_text = "AI % Natural& Language@ Processing#"
normalized_text_4=re.sub(r"[^a-zA-Z0-9\s]", '', raw_text) #Özel karakterleri kaldırma
print("Özel karakterlerin kaldırılması:\n", normalized_text_4)

#Yazım hatalarının düzeltilmesi : textblob kütüphanesi kullanılarak yapılır
from textblob import TextBlob
raw_text= "It is amazig in 2045"
normalized_text_5= TextBlob(raw_text).correct() #Yazım hatalarını düzeltme
print("Yazım hatalarının düzeltilmesi:\n", normalized_text_5)

#html etiketlerinin kaldırılması : beautifulsoup4 kütüphanesi kullanılarak yapılır
from bs4 import BeautifulSoup
raw_html = "<div> 2045 google </div>"
normalized_text_6= BeautifulSoup(raw_html, "html.parser").get_text() #HTML etiketlerini kaldırma
print("HTML etiketlerinin kaldırılması:\n", normalized_text_6)

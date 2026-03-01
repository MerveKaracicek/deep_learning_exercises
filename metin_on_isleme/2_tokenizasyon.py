"""
Tokenizasyon türleri:
- Kelime tokenizasyonu: Metni kelimelere ayırır.
- Cümle tokenizasyonu: Metni cümlelere ayırır.

Kütüphaneler:
- NLTK (Natural Language Toolkit)
"""
import nltk
nltk.download('punkt')

raw_text = "Merhaba Google! Bu bir NLP eğitimidir. NLP eğitiminin ilerleyen aşamalarında LLM konusunu öğrenelim."

# Kelime tokenizasyonu
word_tokens= nltk.word_tokenize(raw_text)
print(f"Kelime Tokenizasyonu:\n{word_tokens}\n")

# Cümle tokenizasyonu
sentence_tokens= nltk.sent_tokenize(raw_text)
print(f"Cümle Tokenizasyonu:\n{sentence_tokens}\n")
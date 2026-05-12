import pandas as pd
import re
import joblib
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

# ====================================
# Fungsi modular (tetap bisa dipanggil sendiri)
# ====================================
def cleaning(teks):
    teks = re.sub(r"(http|https)\S+|@\S+|[^A-Za-z\s?]", "", teks)
    teks = re.sub(r'\s+', ' ', teks).strip()
    return teks

def casefolding(teks):
    return teks.lower()

def tokenizing(teks):
    return word_tokenize(teks)

def normalisasi(tokens, kamus_alay):
    return ([kamus_alay.get(w, w) for w in tokens])

def stopword(tokens, stop_words):
    return [w for w in tokens if w not in stop_words]

def stemming(tokens, stemmer):
    return [stemmer.stem(t) if t not in ["?"] else t for t in tokens]

# ====================================
# Class Preprocessor self-contained
# ====================================
class Preprocessor:
    def __init__(self, kamus_path):
        # Load kamus alay
        df_alay = pd.read_csv(kamus_path, encoding='latin1')
        self.kamus_alay = dict(zip(df_alay['slang'], df_alay['formal']))
        # Load stopwords
        self.stop_words = set(stopwords.words('indonesian'))
        # Buat stemmer
        self.stemmer = StemmerFactory().create_stemmer()

    def preprocess(self, teks):
        teks = cleaning(teks)
        teks = casefolding(teks)
        tokens = tokenizing(teks)
        tokens = normalisasi(tokens, self.kamus_alay)       # Masih token bang
        tokens = stopword(tokens, self.stop_words)          # Masih token ni
        teks = ' '.join(stemming(tokens, self.stemmer))     # Diubah jadi string 
        return teks

# ====================================
# Inisialisasi objek Preprocessor
# ====================================
preprocessor = Preprocessor('NormalisasiKata/kamus_alay.csv')

# ====================================
# Pipeline sklearn self-contained
# ====================================
def preprocess_pipeline(X):
    return X.apply(preprocessor.preprocess)  # X harus pd.Series

pipeline = Pipeline([
    ('preprocess', FunctionTransformer(preprocess_pipeline, validate=False))
])

# ====================================
# Contoh penggunaan untuk dataset
# ====================================
df = pd.read_csv('updated_sarkas_label1.csv',
                 encoding="latin1", sep=";", quotechar='"',
                 engine="python", on_bad_lines="skip")

# Terapkan pipeline ke seluruh dataset
df['full_text'] = pipeline.transform(df['full_text'])

# Hasil preprocessing bisa disimpan ke CSV
df.to_csv('preprocessing_data.csv', index=False)

# ====================================
# Simpan pipeline ke .pkl
# ====================================
joblib.dump(pipeline, 'preprocessor_pipeline.pkl')
print("Pipeline preprocessing self-contained disimpan ke 'preprocessor_pipeline.pkl'")
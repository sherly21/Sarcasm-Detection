import pandas as pd
import re
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

df = pd.read_csv('preprocessing_data.csv',
                 encoding="latin1",  # penting
                 sep=",",            # pakai ; sebagai delimiter
                 quotechar='"',
                 engine="python", on_bad_lines="skip") 

# # EKSTRAKSI FITUR
# # 1. Menghitung fitur tanda tanya
# def count_question_mark(text):
#     return text.count('?')

# # 2. Menghitung kata tawa
# laugh_re = re.compile(r'(ha){2,}|(he){2,}|(hi){2,}|(wk){2,}|wkwk+|wkw|awok+|aowk+|lmao|lol', re.I)
# def count_laughs(text):
#     s = str(text)
#     return len(laugh_re.findall(s))

# def extract_features(df):
#     df['question_count'] = df['full_text'].apply(count_question_mark)
#     df['laugh'] = df['full_text'].apply(count_laughs)
#     return df['question_count', 'laugh']

def add_numeric_features(X):
    laugh_re = re.compile(r'(ha){2,}|(he){2,}|(hi){2,}|(wk){2,}|wkwk+|wkw|awok+|aowk+|lmao|lol', re.I)
    
    # Pastikan X menjadi pd.Series??
    X = pd.Series(X)    # isinya berupa tweet/dataset kolom 'full_text'
    
    df = pd.DataFrame({    # Membuat dataframe yang berisi 3 line di bawah -> full_text, quest_count, laugh
        'full_text': X,
        'question_count': X.apply(lambda x: str(x).count('?')),
        'laugh': X.apply(lambda x: len(laugh_re.findall(str(x))))
    })
    return df   # output berupa DATARAME: kolom 'full_text', 'question_count', 'laugh'

feature_numeric = FunctionTransformer(add_numeric_features, validate=False) # FunctionTransformer = untuk wrap fungsi yg dibuat agar kompatibel/cocok dg pipeline
                                                                            # Agar bisa masuk ke pipeline yg butuh data konsisten (array/series)
# Membuat pipeline dengan ekstraksi fitur, TF-IDF, dan normalisasi
preprocessor = ColumnTransformer(
    transformers=[
        # ('fitur_numeric', numeric_features_extractor, 'full_text'), # Mengekstrak fitur numerik (? dan :D) dari 'full_text'
        ('tfidf', TfidfVectorizer(ngram_range=(1, 5), max_features=5000), 'full_text'),  # Mengubah kolom 'full_text' menjadi representasi TF-IDF
        ('scaler', MinMaxScaler(), ['question_count', 'laugh'])  # Normalisasi fitur numerik dari 'question_count' & 'laugh'
    ])

pipeline = Pipeline([                   # Gabungin langkah2 yg dah dibuat
    ('add_features', feature_numeric),  # Langkah 1. Hitung fitur numerik otomatis dg memanggil 'feature_numeric'
    ('preprocessor', preprocessor),     # Langkah 2. Representasi teks jadi TF-IDF dan normalisasi fitur numerik 
])

# Latih pipeline
X_transformed = pipeline.fit_transform(df['full_text']) # fit_transform = proses melatih dan transformasi (df['full_text']) 
                                                        # Hasil berupa matriks
# Ambil nama fitur TF-IDF
tfidf_features = pipeline.named_steps['preprocessor'].named_transformers_['tfidf'].get_feature_names_out()  # get_feature_names_out = u/mengambil fitur/frasa n-gram yg dihasilkan oleh tf-idf
numeric_features = ['question_count', 'laugh']
all_features = list(tfidf_features) + numeric_features  # Menggabungkan fitur hasil tf-idf + 2 fitur numerik yg akan menjadi kolom di dataframe

# Convert menjadi DataFrame
df_transformed = pd.DataFrame(X_transformed.toarray(), columns=all_features)
print(df_transformed.head())

# # Menyimpan pipeline lengkap
joblib.dump(pipeline, 'tfidf.pkl')
print("Pipeline telah disimpan.")

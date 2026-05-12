import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from ekstraksi import X_transformed  # Mengimpor fungsi tfidf dari file ekstraksi fitur


# Memuat dataset yang sudah diproses
df = pd.read_csv('preprocessing_data.csv', encoding="latin1", sep=",", quotechar='"', engine="python", on_bad_lines="skip")
y = df['sarkas']

# Memisahkan data menjadi data latih dan data uji
X_train, X_test, y_train, y_test = train_test_split(X_transformed, y, test_size=0.2, random_state=42)

# GridSearch untuk tuning parameter SVM
def tuning():
    params = {
        'C': [0.1, 1, 10, 100],  # Bisa mencoba sampai 1000 untuk hyperparameter C
        'kernel': ['linear', 'rbf', 'poly'],  # Jenis kernel yang digunakan
        'gamma': ['scale', 'auto']
    }
    
    grid = GridSearchCV(SVC(), params, cv=5, n_jobs=-1)  # cv=5 untuk 5-fold cross-validation
    grid.fit(X_train, y_train)  # Latih model dengan data latih
    
    print("Best Parameters:", grid.best_params_)  # Menampilkan parameter terbaik
    return grid.best_estimator_  # Mengembalikan model terbaik

# Latih model SVM menggunakan GridSearchCV
best_model = tuning()

# Kamu bisa menguji model terbaik di data uji
print("Accuracy on Test Set:", best_model.score(X_test, y_test))

# Menyimpan model di file .pkl
joblib.dump(best_model, 'best_svm_model.pkl')

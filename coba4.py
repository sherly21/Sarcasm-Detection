import joblib
from prepro1 import pipeline
from flask import Flask, render_template, request, session
import langid
import pandas as pd
import subprocess
import math

app = Flask(__name__)

preprocess_text = joblib.load('preprocessor_pipeline.pkl')
vectorizer = joblib.load('tfidf.pkl')  # Memuat tfidf vectorizer
best_model = joblib.load('best_svm_model.pkl')  # Memuat model SVM yang sudah di-tuning


# Fungsi untuk mengklasifikasikan tweet baru menggunakan model yang sudah dituning
def classify_tweet(tweet_content):
    print(tweet_content)

    processed_tweet = preprocess_text.transform(pd.Series([tweet_content]))

    # Mengubah tweet yang sudah diproses menjadi vektor menggunakan tfidf vectorizer
    tweet_vector = vectorizer.transform(processed_tweet)
    
    # Melakukan prediksi menggunakan model terbaik
    prediction = best_model.predict(tweet_vector)[0]
    
    # Mengembalikan hasil prediksi sebagai label
    return "Sarkasme" if prediction == 1 else "Bukan Sarkasme"

all_tweets = []  # akan menyimpan semua tweet hasil crawling

# Route utama untuk Flask
@app.route('/', methods=['GET', 'POST'])
def index():
    print('========klasifikasi')
    global all_tweets
    page = request.args.get('page', 1, type=int)  # Ambil halaman dari query param, default 1
    per_page = 50  # Jumlah tweet per halaman
    message = None
    tweets = []

    if request.method == 'POST':
        keyword = request.form.get('search', '').strip()
        if not keyword:
            message = "Harap memilih keyword terlebih dahulu"   # Pesan yang tampil kalo kosong
        
        else:
            fetched_tweets = fetch_tweets(keyword)
            
            # Klasifikasi tweet yang sudah diambil
            for tweet in fetched_tweets:
                classification = classify_tweet(tweet)
                tweets.append({'content': tweet, 'classification': classification})
        
        # Simpan tweet di session atau global variable untuk pagination
        all_tweets = tweets
    
    # Ambil halaman saat ini
    start = (page - 1) * per_page
    end = start + per_page
    paginated_tweets = all_tweets[start:end] #if 'all_tweets' in globals() else []

    # Total halaman untuk navigasi
    total_pages = math.ceil(len(all_tweets) / per_page) if all_tweets  else 1 #in globals() # CONTOH: ceil(120/50) = ceil(2.4) = 3 PAGES [math.ceil -> Pembulatan ke atas]
    print(f"Total tweets: {len(all_tweets)}, Total pages: {total_pages}")

    return render_template('index.html', 
                           tweets=paginated_tweets, 
                           page=page, 
                           total_pages=total_pages,
                           message=message)
    # return render_template('index.html', tweets=tweets)

# Fungsi untuk mengambil tweet
def fetch_tweets(keyword):
    print(f'=== Fetching tweets for: {keyword} ===')
    
    search_keyword = f'{keyword} ' #lang:id
    twitter_auth_token = '61acf6e2f97754b3e4462f3bb44a30eed485b0fc'
    output_file = 'tweets.csv'
    command = [
        "npx", "tweet-harvest@2.6.1", "-o", output_file, "-s", search_keyword,
        "--tab", "LATEST", "-l", '600', "--token", twitter_auth_token
    ]

    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, shell=True)
        print("Command executed successfully.")
        print("STDOUT:", result.stdout)  # Output sukses
        print("STDERR:", result.stderr)  # Error jika ada 
    except subprocess.CalledProcessError as e:
        print("Error fetching tweets:", e.stderr)
        return []  # Jika gagal, return list kosong

    # Load hasil pengambilan tweet
    try:
        df = pd.read_csv("C:/src/sarcasm/tweets-data/tweets.csv", delimiter=',')
        tweets = df['full_text'].tolist()
        return list(set(tweets))    #menghapus duplikat dan konversi jadi list lagi biar urut
    except Exception as e:
        print("Error reading tweets file:", str(e))
        return []

if __name__ == '__main__':
    app.run(debug=True)

import os
import urllib.request
import zipfile
import re
import math
import json
import random

DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
ZIP_PATH = "smsspamcollection.zip"
DATA_FILE = "SMSSpamCollection"
MODEL_OUTPUT = "model_data.json"

# Basic English Stop Words
STOP_WORDS = set([
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", 
    "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves", 
    "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are", 
    "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", 
    "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", 
    "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", 
    "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", 
    "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here", 
    "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", 
    "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", 
    "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"
])

def download_and_extract_data():
    if not os.path.exists(DATA_FILE):
        print("Downloading dataset...")
        urllib.request.urlretrieve(DATASET_URL, ZIP_PATH)
        print("Extracting dataset...")
        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(".")
        print("Dataset ready.")
    else:
        print("Dataset already exists.")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text.split()

def load_data():
    documents = []
    labels = []
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 2:
                label_str, text = parts
                label = 1 if label_str == 'spam' else 0
                words = clean_text(text)
                # Filter stop words and short words
                words = [w for w in words if w not in STOP_WORDS and len(w) > 1]
                documents.append(words)
                labels.append(label)
    return documents, labels

def train_test_split(docs, labels, test_ratio=0.2):
    combined = list(zip(docs, labels))
    random.seed(42)
    random.shuffle(combined)
    split_idx = int(len(combined) * (1 - test_ratio))
    train = combined[:split_idx]
    test = combined[split_idx:]
    return (
        [d for d, l in train], [l for d, l in train],
        [d for d, l in test], [l for d, l in test]
    )

def build_vocabulary(documents, min_df=5):
    # Calculate document frequency
    df_counts = {}
    total_docs = len(documents)
    for doc in documents:
        unique_words = set(doc)
        for w in unique_words:
            df_counts[w] = df_counts.get(w, 0) + 1
    
    # Filter by min_df and calculate IDF
    vocab = {}
    idfs = {}
    idx = 0
    for w, df in df_counts.items():
        if df >= min_df:
            vocab[w] = idx
            idx += 1
            # Standard IDF formula
            idfs[w] = math.log((total_docs + 1) / (df + 1)) + 1
            
    return vocab, idfs

def tf_idf_vectorize(documents, vocab, idfs):
    vectors = []
    for doc in documents:
        vec = {}
        total_terms = len(doc)
        if total_terms == 0:
            vectors.append(vec)
            continue
            
        term_counts = {}
        for w in doc:
            if w in vocab:
                term_counts[w] = term_counts.get(w, 0) + 1
                
        for w, count in term_counts.items():
            tf = count / total_terms
            tfidf = tf * idfs[w]
            vec[w] = tfidf
            
        vectors.append(vec)
    return vectors

def sigmoid(z):
    if z < -250:
        return 0.0
    elif z > 250:
        return 1.0
    return 1 / (1 + math.exp(-z))

def train_logistic_regression(X_train, y_train, vocab, epochs=100, lr=0.1):
    print("Training Logistic Regression Model...")
    weights = {w: 0.0 for w in vocab}
    bias = 0.0
    m = len(X_train)
    
    for epoch in range(epochs):
        dw = {w: 0.0 for w in vocab}
        db = 0.0
        
        for i in range(m):
            x = X_train[i]
            y = y_train[i]
            
            # Forward pass
            z = bias
            for w, val in x.items():
                z += weights[w] * val
            
            a = sigmoid(z)
            
            # Backpropagation
            dz = a - y
            for w, val in x.items():
                dw[w] += dz * val
            db += dz
            
        # Update parameters
        for w in vocab:
            weights[w] -= lr * (dw[w] / m)
        bias -= lr * (db / m)
        
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs} completed.")
            
    return weights, bias

def predict(x, weights, bias):
    z = bias
    for w, val in x.items():
        z += weights.get(w, 0.0) * val
    return 1 if sigmoid(z) > 0.5 else 0

def evaluate(X_test, y_test, weights, bias):
    tp = tn = fp = fn = 0
    for i in range(len(X_test)):
        pred = predict(X_test[i], weights, bias)
        actual = y_test[i]
        if pred == 1 and actual == 1:
            tp += 1
        elif pred == 0 and actual == 0:
            tn += 1
        elif pred == 1 and actual == 0:
            fp += 1
        elif pred == 0 and actual == 1:
            fn += 1
            
    accuracy = (tp + tn) / len(X_test) if len(X_test) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    return {
        "accuracy": round(accuracy * 100, 2),
        "precision": round(precision * 100, 2),
        "recall": round(recall * 100, 2),
        "confusion_matrix": {
            "true_positive": tp,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn
        }
    }

def main():
    download_and_extract_data()
    docs, labels = load_data()
    print(f"Loaded {len(docs)} documents.")
    
    train_docs, train_labels, test_docs, test_labels = train_test_split(docs, labels, test_ratio=0.2)
    print(f"Training set: {len(train_docs)}, Test set: {len(test_docs)}")
    
    vocab, idfs = build_vocabulary(train_docs, min_df=5)
    print(f"Vocabulary size: {len(vocab)}")
    
    X_train = tf_idf_vectorize(train_docs, vocab, idfs)
    X_test = tf_idf_vectorize(test_docs, vocab, idfs)
    
    # Train model
    weights, bias = train_logistic_regression(X_train, train_labels, vocab, epochs=500, lr=50.0)
    
    # Evaluate
    metrics = evaluate(X_test, test_labels, weights, bias)
    print("Evaluation Metrics:", metrics)
    
    # Save model
    model_data = {
        "weights": weights,
        "idfs": idfs,
        "bias": bias,
        "metrics": metrics
    }
    
    with open(MODEL_OUTPUT, 'w') as f:
        json.dump(model_data, f)
    print(f"Saved model data to {MODEL_OUTPUT}")

if __name__ == "__main__":
    main()

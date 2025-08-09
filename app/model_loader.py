import pickle
import faiss
from sentence_transformers import SentenceTransformer
import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Load saved model
with open("occupation_model.pkl", "rb") as f:
    data = pickle.load(f)

# Restore FAISS index
index = faiss.deserialize_index(data["faiss_index"])

# Restore other components
embeddings = data["embeddings"]
label = data["label_encoder"]
df = data["df"]
df_2 = data["df_2"]
bert = SentenceTransformer(data["bert_model_name"])

# Cleaning function
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_combine(text: str) -> str:
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

# Search function
def search_occupation(query: str, k: int = 5):
    query_clean = clean_combine(query)
    query_embedding = bert.encode([query_clean])
    distances, indices = index.search(query_embedding.astype('float32'), k)
    
    results = []
    for idx, dist in zip(indices[0], distances[0]):
        results.append({
            "index": int(idx),
            "distance": float(dist),
            "occupational_title": df.iloc[idx]["Occupational Title"],
            "nco_code": df_2.iloc[idx]["NCO 2015"],
            "combine_text": df_2.iloc[idx]["Cleaned_Combine"]
        })
    return results

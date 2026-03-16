import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, LSTM
import pickle
from utils.preprocess import clean_text

# load dataset
df = pd.read_csv("data/resume_dataset.csv")

# text cleaning
X = df["Resume_str"].apply(clean_text)
y = df["Category"]

# label encode
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# tokenizer
tokenizer = Tokenizer(num_words=10000)
tokenizer.fit_on_texts(X)

X_seq = tokenizer.texts_to_sequences(X)
X_pad = pad_sequences(X_seq, maxlen=200)

# train test split
X_train, X_test, y_train, y_test = train_test_split(X_pad, y, test_size=0.2)

# model
model = Sequential()

# Embedding Layer
model.add(Embedding(input_dim=10000, output_dim=128, input_length=100))

# LSTM Layer
model.add(LSTM(128, dropout=0.3, recurrent_dropout=0.3))

# Dense Layer
model.add(Dense(64, activation="relu"))

# Output Layer
model.add(Dense(len(label_encoder.classes_), activation="softmax"))

model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.fit(X_train,y_train,epochs=20,batch_size=32)

# save model
model.save("model/resume_model.h5")

pickle.dump(tokenizer,open("model/tokenizer.pkl","wb"))
pickle.dump(label_encoder,open("model/label_encoder.pkl","wb"))

print("Model training complete")
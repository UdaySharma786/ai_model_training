import os
import shutil
import pandas as pd
import chardet
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Embedding, Bidirectional, LSTM, 
                                     Dense, Dropout, MultiHeadAttention, 
                                     LayerNormalization, GlobalAveragePooling1D)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
tf.random.set_seed(42)

class BinaryClassificationPredictor:
    def __init__(self, max_features=50000, max_len=100, embedding_dim=300):
        self.max_features = max_features
        self.max_len = max_len
        self.embedding_dim = embedding_dim
        self.tokenizer = None
        self.model = None
        self.scaler = StandardScaler()

    def load_data(self, csv_file):
        import chardet

        print(f"Loading data from {csv_file}...")

        with open(csv_file, 'rb') as f:
            rawdata = f.read(10000)
            result = chardet.detect(rawdata)
            encoding = result['encoding']
            print(f"Detected encoding: {encoding}")

        try:
            df = pd.read_csv(csv_file, encoding=encoding)
        except UnicodeDecodeError:
            print(f"⚠️ Could not decode using {encoding}. Trying 'latin1' encoding instead...")
            df = pd.read_csv(csv_file, encoding='latin1')

        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print(f"Null values:\n{df.isnull().sum()}")

        if 'prompt' not in df.columns or 'label' not in df.columns:
            raise ValueError("❌ The CSV must contain 'prompt' and 'label' columns!")

        df = df.dropna(subset=['prompt', 'label'])

        df['label'] = pd.to_numeric(df['label'], errors='coerce')

        before = len(df)
        df = df.dropna(subset=['label'])
        after = len(df)
        print(f"Dropped {before - after} rows with invalid labels")

        df['label'] = df['label'].astype(int)

        df['prompt'] = df['prompt'].astype(str).str.strip()
        df = df[df['prompt'] != '']

        df = df.reset_index(drop=True)
        print(f"Final dataset shape after cleaning: {df.shape}")

        texts = df['prompt'].values
        labels = df['label'].values

        print(f"✅ Matched lengths - texts: {len(texts)}, labels: {len(labels)}")
        print("Label distribution:")
        print(f"Class 0: {np.sum(labels == 0)} samples ({np.sum(labels == 0)/len(labels)*100:.2f}%)")
        print(f"Class 1: {np.sum(labels == 1)} samples ({np.sum(labels == 1)/len(labels)*100:.2f}%)")

        return texts, labels

    def preprocess_data(self, texts, labels):
        self.tokenizer = Tokenizer(num_words=self.max_features, oov_token='<OOV>')
        self.tokenizer.fit_on_texts(texts)

        sequences = self.tokenizer.texts_to_sequences(texts)
        X = pad_sequences(sequences, maxlen=self.max_len)

        y = labels.astype(int)

        print(f"Vocabulary size: {len(self.tokenizer.word_index)}")
        print(f"X shape: {X.shape}, y shape: {y.shape}")
        print(f"Class balance - 0: {np.sum(y==0)}, 1: {np.sum(y==1)}")

        return X, y

    def create_embedding_matrix(self):
        embedding_matrix = np.random.normal(size=(self.max_features, self.embedding_dim))
        return embedding_matrix

    def build_model(self):
        input_layer = Input(shape=(self.max_len,))

        embedding_matrix = self.create_embedding_matrix()
        embedding_layer = Embedding(
            input_dim=self.max_features,
            output_dim=self.embedding_dim,
            weights=[embedding_matrix],
            input_length=self.max_len,
            trainable=False,
            name='static_embedding'
        )(input_layer)

        attention_output = MultiHeadAttention(
            num_heads=8,
            key_dim=64,
            dropout=0.1,
            name='multihead_attention'
        )(embedding_layer, embedding_layer)

        attention_output = LayerNormalization()(attention_output + embedding_layer)

        lstm_output = Bidirectional(
            LSTM(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2),
            name='bidirectional_lstm_1'
        )(attention_output)
        lstm_output = Bidirectional(
            LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2),
            name='bidirectional_lstm_2'
        )(lstm_output)

        pooled_output = GlobalAveragePooling1D()(lstm_output)

        dropout1 = Dropout(0.5)(pooled_output)
        dense1 = Dense(64, activation='relu', name='dense_1')(dropout1)
        dropout2 = Dropout(0.3)(dense1)
        dense2 = Dense(32, activation='relu', name='dense_2')(dropout2)
        dropout3 = Dropout(0.2)(dense2)
        dense3 = Dense(16, activation='relu', name='dense_3')(dropout3)

        output_layer = Dense(1, activation='sigmoid', name='output')(dense3)

        self.model = Model(inputs=input_layer, outputs=output_layer)

        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy', 
            metrics=['accuracy', 'precision', 'recall', tf.keras.metrics.AUC()]
        )

        print(self.model.summary())
        return self.model

    def train_model(self, X_train, y_train, X_val, y_val, epochs=15, batch_size=64):
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True,
            verbose=1
        )

        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=1,
            min_lr=0.00001,
            verbose=1
        )

        checkpoint = ModelCheckpoint(
            filepath='best_model_epoch.h5',
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=False,
            mode='min',
            verbose=1
        )

        history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=[early_stopping, reduce_lr, checkpoint],
            verbose=1
        )

        print("\n✅ Best model saved automatically as 'best_model_epoch.h5'")
        return history

    def evaluate_model(self, X_test, y_test):
        y_pred_proba = self.model.predict(X_test)
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()
        y_true = y_test

        accuracy = accuracy_score(y_true, y_pred)
        auc_roc = roc_auc_score(y_true, y_pred_proba)

        print("\n" + "="*60)
        print("BINARY CLASSIFICATION - MODEL EVALUATION RESULTS")
        print("="*60)
        print(f"Accuracy: {accuracy:.4f}")
        print(f"AUC-ROC: {auc_roc:.4f}")
        print(f"Class 0 Predictions: {np.sum(y_pred == 0)}")
        print(f"Class 1 Predictions: {np.sum(y_pred == 1)}")

        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, target_names=['Class 0', 'Class 1']))

        return y_pred, y_pred_proba, accuracy, auc_roc

    def save_model(self, model_name='binary_classifier'):
        import pickle
        best_model_path = 'best_model_epoch.h5'
        model_path = f'{model_name}.h5'
        if os.path.exists(best_model_path):
            shutil.copy(best_model_path, model_path)
            print(f"✅ Best model copied and saved as {model_path}")
        else:
            self.model.save(model_path)
            print(f"✅ Model saved as {model_path}")

        with open('tokenizer.pkl', 'wb') as f:
            pickle.dump(self.tokenizer, f)
        print("✅ Tokenizer saved as tokenizer.pkl")

    def run_pipeline(self, csv_file, test_size=0.2, val_size=0.2, epochs=15):
        texts, labels = self.load_data(csv_file)

        X, y = self.preprocess_data(texts, labels)
        assert len(X) == len(y), f"Length mismatch after preprocessing: X={len(X)}, y={len(y)}"

        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, random_state=42, stratify=y_temp
        )

        print(f"\nData Split:")
        print(f"Train set: {X_train.shape}, {y_train.shape}")
        print(f"Validation set: {X_val.shape}, {y_val.shape}")
        print(f"Test set: {X_test.shape}, {y_test.shape}")

        if os.path.exists("best_model_epoch.h5"):
            print("🟡 Found existing checkpoint — resuming from 'best_model_epoch.h5'...")
            self.model = tf.keras.models.load_model("best_model_epoch.h5")
        else:
            self.build_model()

        history = self.train_model(X_train, y_train, X_val, y_val, epochs=epochs)

        print("\nGenerating evaluations and visualizations...")
        y_pred, y_pred_proba, accuracy, auc_roc = self.evaluate_model(X_test, y_test)

        self.save_model()

        return history, (X_test, y_test, y_pred, y_pred_proba, accuracy, auc_roc)


if __name__ == "__main__":
    predictor = BinaryClassificationPredictor(
        max_features=50000,
        max_len=100,
        embedding_dim=300
    )

    csv_file_path = "/kaggle/input/new-dataset-hf/dataset_hugging_face.csv" 

    try:
        history, results = predictor.run_pipeline(
            csv_file=csv_file_path,
            test_size=0.2,
            val_size=0.2,
            epochs=15
        )

        print("\n" + "="*60)
        print("BINARY CLASSIFICATION PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("Saved files:")
        print("- best_model_epoch.h5 (Best Epoch Model)")
        print("- binary_classifier.h5 (Final Model Copy)")
        print("- tokenizer.pkl (Text Tokenizer)")
        print("- training_history_classification.png")
        print("- class_distribution.png")
        print("- confusion_matrix.png")
        print("- roc_curve.png")

    except Exception as e:
        print(f"Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()

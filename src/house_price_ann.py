import numpy as np
import pandas as pd
import sys
import logging
import logger
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

from exception import CustomException

def preprocess_data():
    try:
        logging.info("Started data preprocessing.")

        # Load dataset
        df = pd.read_csv("data/raw/data.csv")
        logging.info("Data loaded successfully.")

        # Separate features and target
        X = df.drop("MEDV", axis=1)
        y = df["MEDV"]
        logging.info("Features and target variable separated.")

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        logging.info("Data split into training and testing sets.")

        # Feature scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        logging.info("Data scaled using StandardScaler.")

        # Save processed data
        pd.DataFrame(X_train_scaled).to_csv(
            "data/processed/X_train_scaled.csv", index=False
        )
        pd.DataFrame(X_test_scaled).to_csv(
            "data/processed/X_test_scaled.csv", index=False
        )
        joblib.dump(scaler, "artifacts/model/scaler.pkl")
        logging.info("Preprocessed data saved successfully.")

        return X_train_scaled, X_test_scaled, y_train, y_test, scaler

    except Exception as e:
        logging.error("Error occurred during data preprocessing.")
        raise CustomException(e, sys)
    
        
    
def build_ann(input_dim):
    try:
        logging.info("Started building ANN model.")
        model = Sequential()
        
        model.add(Dense(64, activation="relu", input_dim=input_dim))
        
        model.add(Dense(64, activation="relu"))
        
        model.add(Dense(1))
        
        logging.info("ANN model built successfully.")
        return model
    
    except Exception as e:
        logging.error("Error occurred during ANN model building.")
        raise CustomException(e, sys)
    

def compile_ann(model):
    try:
        logging.info("Started compiling ANN model.")
        model.compile(optimizer=Adam(learning_rate=0.001), loss="mean_squared_error")
        logging.info("ANN model compiled successfully.")
        return model
    
    except Exception as e:
        logging.error("Error occurred during ANN model compilation.")
        raise CustomException(e, sys)
    

def train_ann(model, X_train, y_train):
    try:
        logging.info("Started training ANN model.")
        history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2, verbose=1)
        logging.info("ANN model trained successfully.")
        return history
    
    except Exception as e:
        logging.error("Error occurred during ANN model training.")
        raise CustomException(e, sys)
    

def evaluate_model(model, X_test, y_test):
    try:
        logging.info("Starting model evaluation")

        # Predictions
        y_pred = model.predict(X_test)

        # Metrics
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        logging.info(f"Model Evaluation - MSE: {mse}, R2 Score: {r2}")

        print("Mean Squared Error:", mse)
        print("R2 Score:", r2)

        return y_pred, mse, r2

    except Exception as e:
        logging.error("Error during model evaluation")
        raise CustomException(e, sys)
    

def save_model(model):
    try:
        logging.info("Saving trained model")
        model.save("artifacts/model/ann_house_price_model.h5")
        logging.info("Model saved successfully")

    except Exception as e:
        logging.error("Error while saving model")
        raise CustomException(e, sys)
    

def save_predictions(y_test, y_pred):
    try:
        logging.info("Saving predictions")

        predictions_df = pd.DataFrame({
            "Actual": y_test.values,
            "Predicted": y_pred.flatten()
        })

        predictions_df.to_csv(
            "artifacts/results/predictions.csv",
            index=False
        )

        logging.info("Predictions saved successfully")

    except Exception as e:
        logging.error("Error while saving predictions")
        raise CustomException(e, sys)
    
    
def plot_training_loss(history):
    try:
        logging.info("Saving training loss plot")

        plt.figure()
        plt.plot(history.history["loss"], label="Training Loss")
        plt.plot(history.history["val_loss"], label="Validation Loss")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.legend()
        plt.title("ANN Training Loss")

        plt.savefig("artifacts/plots/training_loss.png")
        plt.close()

        logging.info("Training loss plot saved")

    except Exception as e:
        logging.error("Error while saving training plot")
        raise CustomException(e, sys)
    
    
if __name__ == "__main__":
    # Preprocessing
    X_train_scaled, X_test_scaled, y_train, y_test, scaler = preprocess_data()

    # Build & train ANN
    model = build_ann(input_dim=X_train_scaled.shape[1])
    model = compile_ann(model)
    history = train_ann(model, X_train_scaled, y_train)

    # Evaluation
    y_pred, mse, r2 = evaluate_model(model, X_test_scaled, y_test)

    # Save artifacts
    save_model(model)
    save_predictions(y_test, y_pred)
    plot_training_loss(history)

    logging.info("House Price ANN pipeline completed successfully")
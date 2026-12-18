"""
automate_Nama-siswa.py
----------------------
Versi otomatis dari tahapan preprocessing pada notebook Eksperimen_Nama-siswa.ipynb.
Urutan langkahnya SAMA dengan notebook:
  1. Memuat dataset
  2. Membersihkan data (drop kolom ID, perbaiki TotalCharges, hapus duplikat, tangani outlier)
  3. Encoding (target, fitur biner, one-hot)
  4. Split train/test + standarisasi fitur numerik
  5. Menyimpan hasil ke folder telco_churn_preprocessing

Cara pakai (dari folder preprocessing/):
    python automate_Nama-siswa.py
    python automate_Nama-siswa.py --input ../telco_churn_raw/Telco-Customer-Churn.csv --output telco_churn_preprocessing
"""
import argparse
import os

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------- Konstanta (sama persis dengan notebook) ----------
TARGET = "Churn"
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_COLS = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
ADDON_COLS = [
    "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
ONEHOT_COLS = ["InternetService", "Contract", "PaymentMethod"]
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_data(path: str) -> pd.DataFrame:
    """Memuat dataset mentah dari file CSV."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan data: drop ID, perbaiki TotalCharges, hapus duplikat, clip outlier."""
    df = df.copy()

    # customerID hanya pengenal unik, tidak berguna untuk model
    df = df.drop(columns=["customerID"])

    # TotalCharges bertipe object karena ada string kosong -> ubah ke angka.
    # Baris kosong adalah pelanggan baru (tenure = 0), jadi diisi 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    # Hapus baris duplikat
    df = df.drop_duplicates().reset_index(drop=True)

    # Outlier: batasi nilai di luar [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
    for col in NUMERIC_COLS:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        df[col] = df[col].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)

    return df


def encode_data(df: pd.DataFrame) -> pd.DataFrame:
    """Encoding kolom kategorikal menjadi angka."""
    df = df.copy()

    # Target: No -> 0, Yes -> 1
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})

    # Kolom add-on: "No internet service"/"No phone service" disamakan dengan "No"
    for col in ADDON_COLS:
        df[col] = df[col].replace({"No internet service": "No", "No phone service": "No"})
    binary_all = BINARY_COLS + ADDON_COLS

    # Kolom biner -> 0/1
    for col in binary_all:
        df[col] = df[col].map({"No": 0, "Yes": 1, "Female": 0, "Male": 1})

    # One-hot encoding untuk kolom multi-kategori
    df = pd.get_dummies(df, columns=ONEHOT_COLS, drop_first=True, dtype=int)
    return df


def split_and_scale(df: pd.DataFrame):
    """Split train/test (stratified) lalu standarisasi fitur numerik (fit hanya di train)."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_test = X_train.copy(), X_test.copy()

    scaler = StandardScaler()
    X_train[NUMERIC_COLS] = scaler.fit_transform(X_train[NUMERIC_COLS])
    X_test[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])

    train = pd.concat([X_train, y_train], axis=1)
    test = pd.concat([X_test, y_test], axis=1)
    return train, test, scaler


def save_data(train, test, scaler, output_dir: str) -> None:
    """Menyimpan data siap latih dan scaler."""
    os.makedirs(output_dir, exist_ok=True)
    train.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    test.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    joblib.dump(scaler, os.path.join(output_dir, "scaler.joblib"))


def run_preprocessing(input_path: str, output_dir: str):
    """Pipeline lengkap: raw -> data siap dilatih. Mengembalikan (train, test)."""
    df = load_data(input_path)
    df = clean_data(df)
    df = encode_data(df)
    train, test, scaler = split_and_scale(df)
    save_data(train, test, scaler, output_dir)
    print(f"Selesai. train={train.shape}, test={test.shape} -> {output_dir}")
    return train, test


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Preprocessing otomatis dataset Telco Churn")
    parser.add_argument(
        "--input",
        default=os.path.join(here, "..", "telco_churn_raw", "Telco-Customer-Churn.csv"),
    )
    parser.add_argument("--output", default=os.path.join(here, "telco_churn_preprocessing"))
    args = parser.parse_args()
    run_preprocessing(args.input, args.output)

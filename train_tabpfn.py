# train_tabpfn.py
print("🚀 Starting TabPFN training...")

import os
import pandas as pd
from sklearn.model_selection import train_test_split
import pickle

# First, let's check if TabPFN is installed
try:
    from tabpfn import TabPFNClassifier
    import torch
    print("✅ TabPFN imported successfully!")
except ImportError:
    print("❌ Installing TabPFN and torch...")
    os.system("pip install tabpfn torch")
    from tabpfn import TabPFNClassifier
    import torch

# Navigate to correct directory and load data
print("📂 Loading data...")
df = pd.read_csv('dataset/Churn_Modelling.csv')
df = df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1)
X = df.drop('Exited', axis=1)
y = df['Exited']
print(f"Data loaded: {X.shape} samples")

# SOLUTION: Use smaller dataset for CPU training (TabPFN limit)
print("🔧 Preparing data for TabPFN (CPU optimization)...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# For CPU training, use only 800 samples (under 1000 limit)
if len(X_train) > 800:
    X_train_small = X_train[:800]
    y_train_small = y_train[:800]
    print(f"Using {len(X_train_small)} samples for CPU training (TabPFN limit)")
else:
    X_train_small = X_train
    y_train_small = y_train

print(f"Final training set: {X_train_small.shape}")

# Train TabPFN with FIXED parameters
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"🔥 Using device: {device}")

# CORRECT initialization - no seed parameter, add ignore_pretraining_limits for CPU
if device == 'cpu':
    tabpfn = TabPFNClassifier(device=device, ignore_pretraining_limits=True)
else:
    tabpfn = TabPFNClassifier(device=device)

print("🧠 Training TabPFN Foundation Model...")
tabpfn.fit(X_train_small, y_train_small)
print("✅ TabPFN training complete!")

# Evaluate on test set
y_pred = tabpfn.predict(X_test[:200])  # Test on small subset for speed
accuracy = (y_pred == y_test[:200]).mean()
print(f"📊 TabPFN accuracy on test subset: {accuracy:.3f}")

# Save to Artifacts folder
print("💾 Saving TabPFN model...")
os.makedirs('Artifacts', exist_ok=True)
pickle.dump(tabpfn, open('Artifacts/tabpfn_fitted.pkl', 'wb'))

# Verify save
if os.path.exists('Artifacts/tabpfn_fitted.pkl'):
    size = os.path.getsize('Artifacts/tabpfn_fitted.pkl')
    print(f"✅ TabPFN saved successfully! ({size:,} bytes)")
    print("🎉 Your ensemble app is ready!")
else:
    print("❌ Save failed!")

print("\n🚀 Now run: streamlit run app.py")

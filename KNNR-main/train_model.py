import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsRegressor

# Load dataset
df = pd.read_csv("data/zomato.csv", encoding='latin1')

# Clean columns
df.columns = (
    df.columns
    .str.strip()
    .str.replace(" ","_")
    .str.lower()
)

# Remove null values
df.dropna(inplace=True)

# Encode categorical columns
label_encoders={}

for col in df.select_dtypes(include='object').columns:

    le=LabelEncoder()

    df[col]=le.fit_transform(
        df[col].astype(str)
    )

    label_encoders[col]=le


target="average_cost_for_two"

X=df.drop(target,axis=1)
y=df[target]

X_train,X_test,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling
scaler=StandardScaler()

X_train_scaled=scaler.fit_transform(X_train)

# Train Model
model=KNeighborsRegressor(
    n_neighbors=5
)

model.fit(
    X_train_scaled,
    y_train
)

# Save model
pickle.dump(
    model,
    open("models/knn_model.pkl","wb")
)

pickle.dump(
    scaler,
    open("models/scaler.pkl","wb")
)

pickle.dump(
    label_encoders,
    open("models/encoders.pkl","wb")
)

print("Model Saved")
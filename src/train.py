import os
import numpy as np
from tqdm import tqdm
from preprocess import extract_feature, is_audio_file
from sklearn.model_selection import train_test_split
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "..", "dataset")

X = []
y = []

folders = ["non_wake", "wake"]

for label, folder in enumerate(folders):

    path = os.path.join(DATASET_PATH, folder)

    for file in tqdm(os.listdir(path)):

        if not is_audio_file(file):
            continue

        file_path = os.path.join(path, file)

        try:

            feature = extract_feature(file_path)

            X.append(feature)

            y.append(label)

        except Exception as e:

            print("skip:", file)


X = np.array(X)
y = np.array(y)

X = X[..., np.newaxis]

print("Dataset shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


model = tf.keras.models.Sequential([

    tf.keras.layers.Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(40,44,1)
    ),

    tf.keras.layers.MaxPooling2D((2,2)),

    tf.keras.layers.Conv2D(
        64,
        (3,3),
        activation='relu'
    ),

    tf.keras.layers.MaxPooling2D((2,2)),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        64,
        activation='relu'
    ),

    tf.keras.layers.Dense(
        1,
        activation='sigmoid'
    )
])


model.compile(

    optimizer='adam',

    loss='binary_crossentropy',

    metrics=['accuracy']

)

model.summary()

model.fit(

    X_train,
    y_train,

    epochs=20,

    batch_size=16,

    validation_data=(X_test, y_test)

)

model.save("../model/wake_word_model.h5")
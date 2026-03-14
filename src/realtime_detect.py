import sounddevice as sd
import numpy as np
import tensorflow as tf
from preprocess import extract_feature
import tempfile
import soundfile as sf

SAMPLE_RATE = 16000
DURATION = 1

print("Loading model...")

model = tf.keras.models.load_model("../model/wake_word_model.h5")

print("Listening... (press Ctrl+C to stop)")

while True:

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1
    )

    sd.wait()

    audio = audio.flatten()

    temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)

    sf.write(temp_file.name, audio, SAMPLE_RATE)

    feature = extract_feature(temp_file.name)

    feature = feature[np.newaxis, ..., np.newaxis]

    pred = model.predict(feature, verbose=0)[0][0]

    if pred > 0.5:

        print("🔥 Wake word detected!", round(pred,3))

    else:

        print("...", round(pred,3))
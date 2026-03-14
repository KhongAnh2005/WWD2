import librosa
import numpy as np

SAMPLE_RATE = 16000
N_MELS = 40
MAX_LEN = 44

SUPPORTED_FORMATS = (
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
    ".ogg",
    ".aac"
)

def is_audio_file(file):

    return file.lower().endswith(SUPPORTED_FORMATS)


def extract_feature(file_path):

    audio, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=N_MELS
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    if mel_db.shape[1] < MAX_LEN:

        pad = MAX_LEN - mel_db.shape[1]

        mel_db = np.pad(
            mel_db,
            ((0,0),(0,pad)),
            mode="constant"
        )

    else:

        mel_db = mel_db[:, :MAX_LEN]

    return mel_db
import os
import tempfile

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import librosa
import librosa.display

from scipy.signal import firwin, lfilter
from tensorflow.keras.models import load_model


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="DeepFakeVoice Detector",
    page_icon="🎙️",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        text-align: center;
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        margin-bottom: 30px;
    }

    .result-box {
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        margin-top: 15px;
        margin-bottom: 20px;
    }

    .fake {
        background-color: #fee2e2;
        border: 2px solid #dc2626;
    }

    .real {
        background-color: #dcfce7;
        border: 2px solid #16a34a;
    }

    .result-title {
        font-size: 30px;
        font-weight: 700;
    }

    .probability {
        font-size: 20px;
        margin-top: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# CONSTANTS
# ============================================================

SR = 16000

NUM_TAPS = 101
LOW_CUT = 80
HIGH_CUT = 4000

MODEL_PATH = "best_deepfake_voice_cnn.keras"


# ============================================================
# FIR FILTER
# ============================================================

fir_coeff = firwin(
    NUM_TAPS,
    [LOW_CUT, HIGH_CUT],
    pass_zero=False,
    fs=SR
)


# ============================================================
# LOAD CNN MODEL
# ============================================================

@st.cache_resource
def load_cnn():

    if not os.path.exists(MODEL_PATH):
        return None

    return load_model(MODEL_PATH)


cnn = load_cnn()


# ============================================================
# DSP PREPROCESSING
# ============================================================

def preprocess_audio(audio):

    # ---------------------------------------------
    # FIR FILTER
    # ---------------------------------------------

    filtered_audio = lfilter(
        fir_coeff,
        1.0,
        audio
    )

    # ---------------------------------------------
    # FFT
    # ---------------------------------------------

    fft_result = np.fft.rfft(filtered_audio)

    frequencies = np.fft.rfftfreq(
        len(filtered_audio),
        d=1 / SR
    )

    magnitude = np.abs(fft_result)

    magnitude_db = 20 * np.log10(
        magnitude + 1e-10
    )

    # ---------------------------------------------
    # MEL SPECTROGRAM
    # ---------------------------------------------

    mel = librosa.feature.melspectrogram(
        y=filtered_audio,
        sr=SR,
        n_fft=1024,
        hop_length=256,
        n_mels=128,
        fmax=8000
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    return (
        filtered_audio,
        frequencies,
        magnitude_db,
        mel_db
    )


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="main-title">🎙️ DeepFakeVoice Detector</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Based Deepfake Voice Detection using DSP + CNN'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ System Information")

    st.write("**Sampling Rate:** 16 kHz")

    st.write("**FIR Filter:** Band-pass")

    st.write("**FIR Taps:** 101")

    st.write("**Passband:** 80 Hz – 4 kHz")

    st.write("**Feature:** Mel-Spectrogram")

    st.write("**Classifier:** CNN")

    st.divider()

    st.subheader("📊 Model Performance")

    st.metric(
        "ROC-AUC",
        "0.90"
    )

    st.caption(
        "ROC-AUC obtained during your test evaluation."
    )


# ============================================================
# MODEL CHECK
# ============================================================

if cnn is None:

    st.error(
        "CNN model not found. "
        "Place 'best_deepfake_voice_cnn.keras' "
        "in the same folder as app.py."
    )

    st.stop()


# ============================================================
# FILE UPLOAD
# ============================================================

st.subheader("🎤 Upload Audio")

uploaded_file = st.file_uploader(
    "Upload a WAV audio file",
    type=["wav"]
)


# ============================================================
# ANALYSIS
# ============================================================

if uploaded_file is not None:

    st.audio(
        uploaded_file,
        format="audio/wav"
    )

    if st.button(
        "🔍 Analyze Audio",
        use_container_width=True
    ):

        with st.spinner(
            "Running DSP analysis and CNN prediction..."
        ):

            # -----------------------------------------
            # SAVE TEMPORARY FILE
            # -----------------------------------------

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".wav"
            ) as temp_file:

                temp_file.write(
                    uploaded_file.getbuffer()
                )

                temp_path = temp_file.name

            try:

                # -----------------------------------------
                # LOAD AUDIO
                # -----------------------------------------

                audio, _ = librosa.load(
                    temp_path,
                    sr=SR,
                    mono=True
                )

                duration = len(audio) / SR

                # -----------------------------------------
                # DSP PROCESSING
                # -----------------------------------------

                (
                    filtered_audio,
                    frequencies,
                    magnitude_db,
                    mel_db
                ) = preprocess_audio(audio)

                # -----------------------------------------
                # PREPARE CNN INPUT
                # -----------------------------------------

                # The training pipeline used 2-second audio.
                # Therefore make the input exactly 2 seconds.

                target_length = SR * 2

                if len(audio) < target_length:

                    audio_for_cnn = np.pad(
                        audio,
                        (0, target_length - len(audio))
                    )

                else:

                    audio_for_cnn = audio[
                        :target_length
                    ]

                filtered_for_cnn = lfilter(
                    fir_coeff,
                    1.0,
                    audio_for_cnn
                )

                mel_for_cnn = librosa.feature.melspectrogram(
                    y=filtered_for_cnn,
                    sr=SR,
                    n_fft=1024,
                    hop_length=256,
                    n_mels=128,
                    fmax=8000
                )

                mel_for_cnn = librosa.power_to_db(
                    mel_for_cnn,
                    ref=np.max
                )

                # -----------------------------------------
                # CNN INPUT SHAPE
                # -----------------------------------------

                model_input = (
                    mel_for_cnn[
                        np.newaxis,
                        ...,
                        np.newaxis
                    ]
                )

                # -----------------------------------------
                # CNN PREDICTION
                # -----------------------------------------

                prob_fake = float(
                    cnn.predict(
                        model_input,
                        verbose=0
                    )[0][0]
                )

                prob_real = 1.0 - prob_fake

                # -----------------------------------------
                # CLASSIFICATION
                # -----------------------------------------

                if prob_fake >= 0.5:

                    prediction = "FAKE / AI-GENERATED"

                else:

                    prediction = "REAL / HUMAN"


                # ====================================================
                # AUDIO INFORMATION
                # ====================================================

                st.subheader("🎵 Audio Information")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "File",
                        uploaded_file.name
                    )

                with col2:
                    st.metric(
                        "Duration",
                        f"{duration:.2f} sec"
                    )

                with col3:
                    st.metric(
                        "Sampling Rate",
                        f"{SR} Hz"
                    )


                # ============================================================
                # PROBABILITY BAR
                # ============================================================

                st.subheader("📊 Prediction Scores")

                col1, col2 = st.columns(2)

                with col1:

                    st.write(
                        f"🟢 REAL – {prob_real*100:.2f}%"
                    )

                    st.progress(
                        int(prob_real * 100)
                    )

                with col2:

                    st.write(
                        f"🔴 FAKE – {prob_fake*100:.2f}%"
                    )

                    st.progress(
                        int(prob_fake * 100)
                    )


                # ====================================================
                # RESULT
                # ====================================================

                st.subheader("🤖 Detection Result")

                if prob_fake >= 0.5:

                    st.markdown(
                        f"""
                        <div class="result-box fake">
                        <div class="result-title" style="color: black;">

                        🔴 {prediction}
                        </div>
                        <div class="probability" style="color: black;">
 
                        FAKE score: <b>{prob_fake*100:.2f}%</b>
                        <br>
                        REAL score: <b>{prob_real*100:.2f}%</b>
                        </div>

                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                else:

                    st.markdown(
                        f"""
                        <div class="result-box real">
                        <div class="result-title" style="color: black;">

                        🟢 {prediction}
                        </div>

                        <div class="probability" style="color: black;">
                        REAL score: <b>{prob_real*100:.2f}%</b>
                        <br>
                        FAKE score: <b>{prob_fake*100:.2f}%</b>
                        </div>

                        </div>
                        """,
                        unsafe_allow_html=True
                    )


                # ====================================================
                # DSP VISUALIZATION
                # ====================================================

                st.subheader("📡 DSP Analysis")


                col1, col2 = st.columns(2)


                # -----------------------------------------
                # ORIGINAL WAVEFORM
                # -----------------------------------------

                with col1:

                    fig, ax = plt.subplots(
                        figsize=(8, 4)
                    )

                    librosa.display.waveshow(
                        audio,
                        sr=SR,
                        ax=ax
                    )

                    ax.set_title(
                        "Original Audio Waveform"
                    )

                    ax.set_xlabel(
                        "Time (seconds)"
                    )

                    ax.set_ylabel(
                        "Amplitude"
                    )

                    st.pyplot(fig)

                    plt.close(fig)


                # -----------------------------------------
                # FILTERED WAVEFORM
                # -----------------------------------------

                with col2:

                    fig, ax = plt.subplots(
                        figsize=(8, 4)
                    )

                    librosa.display.waveshow(
                        filtered_audio,
                        sr=SR,
                        ax=ax
                    )

                    ax.set_title(
                        "FIR Filtered Waveform"
                    )

                    ax.set_xlabel(
                        "Time (seconds)"
                    )

                    ax.set_ylabel(
                        "Amplitude"
                    )

                    st.pyplot(fig)

                    plt.close(fig)


                # ====================================================
                # FFT
                # ====================================================

                st.subheader(
                    "📊 FFT Frequency Spectrum"
                )

                fig, ax = plt.subplots(
                    figsize=(12, 4)
                )

                ax.plot(
                    frequencies,
                    magnitude_db
                )

                ax.set_xlim(
                    0,
                    8000
                )

                ax.set_xlabel(
                    "Frequency (Hz)"
                )

                ax.set_ylabel(
                    "Magnitude (dB)"
                )

                ax.set_title(
                    "FFT Spectrum after FIR Filtering"
                )

                ax.grid()

                st.pyplot(fig)

                plt.close(fig)


                # ====================================================
                # MEL SPECTROGRAM
                # ====================================================

                st.subheader(
                    "🌈 Mel-Spectrogram"
                )

                fig, ax = plt.subplots(
                    figsize=(12, 5)
                )

                img = librosa.display.specshow(
                    mel_for_cnn,
                    sr=SR,
                    hop_length=256,
                    x_axis="time",
                    y_axis="mel",
                    ax=ax
                )

                ax.set_title(
                    "Mel-Spectrogram used by CNN"
                )

                fig.colorbar(
                    img,
                    ax=ax,
                    format="%+2.0f dB"
                )

                st.pyplot(fig)

                plt.close(fig)


                # ====================================================
                # PIPELINE
                # ====================================================

                st.subheader(
                    "🔄 DSP + AI Pipeline"
                )

                st.markdown("""
<div style="
    background:linear-gradient(90deg,#e3f2fd,#ffffff);
    padding:25px;
    border-radius:15px;
    text-align:center;
    font-size:22px;
    font-weight:700;
    color:#1a1a1a;
    border:1px solid #2196F3;">

🎤 Audio
➜
🔧 FIR Filter
➜
📊 FFT
➜
🌈 Mel Spectrogram
➜
🧠 CNN
➜
🎯 Prediction (REAL / FAKE)

</div>
""", unsafe_allow_html=True)


            finally:

                # -----------------------------------------
                # DELETE TEMP FILE
                # -----------------------------------------

                if os.path.exists(temp_path):

                    os.remove(temp_path)


else:

    st.info(
        "👆 Upload a WAV file above to start the analysis."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "AI-Based Deepfake Voice Detection | "
    "DSP: FIR + FFT + Mel-Spectrogram | "
    "Classifier: CNN"
)
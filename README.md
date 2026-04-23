# 🦻 Audio Source Separation for Hearing Aids
### Real-Time Speech Enhancement using STFT + Wiener Filter

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Signal Processing](https://img.shields.io/badge/Domain-Signal%20Processing-orange.svg)]()

> Implemented the core algorithm that runs inside commercial hearing aids — using only open-source Python. A ₹50,000 hearing aid runs this math. We built it from scratch.

---

## 🎯 Problem Statement

**63 million Indians** have disabling hearing loss. Only 1 in 10 can afford a hearing aid (₹50,000–₹5,00,000). Commercial hearing aids are expensive because of proprietary signal processing chips.

This project implements the **exact algorithm** running inside those devices — open source, hardware-agnostic, deployable on a ₹800 Raspberry Pi Zero.

---

## 🧠 How It Works

```
Noisy Audio Input
      ↓
STFT  →  Convert time domain to frequency domain
      ↓
Noise Estimation  →  Fingerprint noise from first 150ms
      ↓
Wiener Filter  →  Suppress noise frequencies, keep speech
      ↓
Inverse STFT  →  Reconstruct clean audio
      ↓
Clean Audio Output + SNR Metric
```

### The Core Math
The Wiener filter computes an optimal gain for each frequency bin:

```
H(f) = |Speech|² / (|Speech|² + |Noise|²)
```

- Gain → 1 when frequency is mostly speech → **keep it**
- Gain → 0 when frequency is mostly noise → **suppress it**

This is mathematically proven to be the best possible linear estimator.

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Sample Rate | 16,000 Hz |
| FFT Size | 512 bins |
| Hop Length | 128 samples |
| SNR Before | ~5–11 dB |
| SNR After | +8 to +15 dB improvement |

![Results](results/audio_separation_results.png)

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/Arnavsharma2005/audio-source-separation.git
cd audio-source-separation
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run with synthetic signals (no files needed)
```bash
python audio_source_separation.py
```

### 4. Run with your own audio files
```bash
# Place your_speech.mp3 and your_noise.mp3 in the project folder
# Then edit line 270 in the script:
speech, noise = load_or_generate("your_speech.mp3", "your_noise.mp3")
python audio_source_separation.py
```

---

## 📁 Project Structure

```
audio-source-separation/
│
├── audio_source_separation.py   # Main script
├── requirements.txt             # Dependencies
├── README.md                    # This file
│
├── samples/                     # Sample audio files
│   ├── your_speech.mp3          # Input speech
│   └── your_noise.mp3           # Background noise
│
└── results/                     # Output files
    ├── audio_separation_results.png  # Visualization
    ├── noisy_input.wav               # Mixed audio
    └── clean_output.wav              # Cleaned audio
```

---

## 🔬 Technical Details

### STFT (Short-Time Fourier Transform)
Breaks audio into overlapping windows and applies FFT on each. Converts 1D time signal into 2D time-frequency representation where speech and noise become separable.

### Noise Estimation
Assumes first 20 frames (~150ms) contain only noise. Computes average power spectrum of this region as the noise fingerprint.

### Wiener Filter
Estimates speech power by subtracting noise power from total power. Computes optimal gain per frequency bin. Beta parameter (0.002) prevents gain from hitting zero and causing musical noise artifacts.

### SNR (Signal-to-Noise Ratio)
Industry standard metric in decibels:
```
SNR = 10 × log10(Signal Power / Noise Power)
```
Higher is better. Every dB improvement = measurable speech clarity gain.

---

## 🌍 Real World Applications

| Application | Company |
|-------------|---------|
| Hearing Aids | Starkey, Phonak, Widex |
| Video Calls | Zoom, Microsoft Teams, Google Meet |
| Smart Speakers | Amazon Alexa, Google Home |
| Cochlear Implants | Cochlear, MED-EL |
| Voice Assistants | Siri, Cortana |

---

## 💡 Future Scope

- [ ] Deep learning based speech enhancement (MetricGAN+)
- [ ] Real-time processing via microphone input
- [ ] Mobile deployment on Android using TensorFlow Lite
- [ ] Multi-speaker separation (cocktail party problem)
- [ ] Raspberry Pi Zero deployment for affordable hearing aid prototype

---

## 📚 References

- Wiener, N. (1949). *Extrapolation, Interpolation, and Smoothing of Stationary Time Series*
- Loizou, P.C. (2007). *Speech Enhancement: Theory and Practice*
- PhysioNet BIDMC PPG Dataset

---

## 👤 Author

**Arnav Sharma**
- GitHub: [@Arnavsharma2005](https://github.com/Arnavsharma2005)
- Department of Electronics & Communication Engineering

---

## 📄 License

MIT License — free to use, modify, and distribute.

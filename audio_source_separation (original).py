"""
Real-Time Audio Source Separation for Hearing Aids
====================================================
Separates speech from background noise using STFT + Wiener Filter.
Computes SNR improvement as a quantitative metric.

Requirements:
    pip install numpy scipy matplotlib librosa soundfile
    
Dataset: Download any speech + noise sample, or use the built-in sine wave demo.
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as signal
import librosa
import librosa.display
import soundfile as sf
import os

# ─────────────────────────────────────────────
# PARAMETERS
# ─────────────────────────────────────────────
SR          = 16000      # Sample rate (Hz)
N_FFT       = 512        # FFT window size
HOP_LENGTH  = 128        # STFT hop length
NOISE_SCALE = 0.4        # How loud the noise is (0 to 1)
WIENER_BETA = 0.002      # Wiener filter over-subtraction floor (prevents musical noise)

# ─────────────────────────────────────────────
# STEP 1: LOAD OR GENERATE SIGNALS
# ─────────────────────────────────────────────

def load_or_generate(speech_path=None, noise_path=None):
    """
    Load real audio files if provided, else generate synthetic demo signals.
    Speech: a simple voiced tone (simulate vowel).
    Noise: band-limited random noise (simulate cafeteria/traffic).
    """
    duration = 3.0  # seconds

    if speech_path and os.path.exists(speech_path):
        speech, _ = librosa.load(speech_path, sr=SR, duration=duration, mono=True)
    else:
        print("[INFO] No speech file found. Generating synthetic speech signal.")
        t = np.linspace(0, duration, int(SR * duration))
        # Simulate voiced speech: fundamental + harmonics
        speech = (0.6 * np.sin(2 * np.pi * 200 * t) +
                  0.3 * np.sin(2 * np.pi * 400 * t) +
                  0.1 * np.sin(2 * np.pi * 800 * t))
        # Add amplitude modulation to simulate natural speech rhythm
        modulation = 0.5 * (1 + np.sin(2 * np.pi * 3 * t))
        speech = speech * modulation
        speech = speech / np.max(np.abs(speech))

    if noise_path and os.path.exists(noise_path):
        noise, _ = librosa.load(noise_path, sr=SR, duration=duration, mono=True)
        noise = noise[:len(speech)]
    else:
        print("[INFO] No noise file found. Generating synthetic background noise.")
        np.random.seed(42)
        white = np.random.randn(len(speech))
        # Band-limit to simulate cafeteria noise (200Hz - 3kHz)
        b, a = signal.butter(4, [200 / (SR / 2), 3000 / (SR / 2)], btype='band')
        noise = signal.filtfilt(b, a, white)
        noise = noise / np.max(np.abs(noise))

    # Pad/trim to same length
    min_len = min(len(speech), len(noise))
    speech, noise = speech[:min_len], noise[:min_len]

    return speech, noise


# ─────────────────────────────────────────────
# STEP 2: MIX SIGNALS
# ─────────────────────────────────────────────

def mix_signals(speech, noise, noise_scale=NOISE_SCALE):
    """Mix clean speech with scaled noise."""
    noisy = speech + noise_scale * noise
    # Normalize
    noisy = noisy / np.max(np.abs(noisy))
    return noisy


# ─────────────────────────────────────────────
# STEP 3: WIENER FILTER (STFT domain)
# ─────────────────────────────────────────────

def wiener_filter(noisy_signal, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, beta=WIENER_BETA):
    """
    Spectral Wiener Filter:
    1. Compute STFT of noisy signal.
    2. Estimate noise power from first 0.2s (assumed silence/noise only).
    3. Compute Wiener gain: H(f) = |S|^2 / (|S|^2 + |N|^2)
    4. Apply gain and reconstruct via ISTFT.
    """
    # STFT
    stft = librosa.stft(noisy_signal, n_fft=n_fft, hop_length=hop_length)
    magnitude  = np.abs(stft)
    phase      = np.angle(stft)
    power      = magnitude ** 2

    # Noise estimation: average power of first 20 frames (~0.2s)
    noise_frames = 20
    noise_power  = np.mean(power[:, :noise_frames], axis=1, keepdims=True)
    noise_power  = np.tile(noise_power, (1, power.shape[1]))

    # Wiener gain
    signal_power_est = np.maximum(power - noise_power, 0)
    wiener_gain      = signal_power_est / (signal_power_est + noise_power + beta)

    # Apply gain
    clean_magnitude = wiener_gain * magnitude
    clean_stft      = clean_magnitude * np.exp(1j * phase)

    # ISTFT
    clean_signal = librosa.istft(clean_stft, hop_length=hop_length)

    return clean_signal, magnitude, clean_magnitude, noise_power


# ─────────────────────────────────────────────
# STEP 4: SNR CALCULATION
# ─────────────────────────────────────────────

def compute_snr(clean, degraded):
    """Signal-to-Noise Ratio in dB."""
    min_len  = min(len(clean), len(degraded))
    clean    = clean[:min_len]
    degraded = degraded[:min_len]
    noise    = degraded - clean
    snr      = 10 * np.log10(np.sum(clean**2) / (np.sum(noise**2) + 1e-10))
    return snr


# ─────────────────────────────────────────────
# STEP 5: VISUALIZATION (Presentation-ready)
# ─────────────────────────────────────────────

def plot_results(speech, noisy, cleaned, sr, n_fft, hop_length,
                 orig_mag, clean_mag, noise_power, snr_before, snr_after):

    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor('#0d1117')
    plt.rcParams['text.color']  = 'white'
    plt.rcParams['axes.facecolor'] = '#161b22'
    plt.rcParams['axes.edgecolor'] = '#30363d'
    plt.rcParams['axes.labelcolor'] = 'white'
    plt.rcParams['xtick.color'] = '#8b949e'
    plt.rcParams['ytick.color'] = '#8b949e'
    plt.rcParams['grid.color']  = '#21262d'

    t = np.linspace(0, len(speech) / sr, len(speech))
    t_clean = np.linspace(0, len(cleaned) / sr, len(cleaned))

    # ── Row 1: Waveforms ──────────────────────────────────
    ax1 = fig.add_subplot(3, 3, 1)
    ax1.plot(t, speech, color='#3fb950', linewidth=0.8)
    ax1.set_title('Clean Speech', color='#3fb950', fontsize=11, fontweight='bold')
    ax1.set_xlabel('Time (s)'); ax1.set_ylabel('Amplitude')
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(3, 3, 2)
    ax2.plot(t, noisy[:len(t)], color='#f85149', linewidth=0.8)
    ax2.set_title('Noisy Signal (Input)', color='#f85149', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Time (s)')
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(3, 3, 3)
    ax3.plot(t_clean, cleaned, color='#58a6ff', linewidth=0.8)
    ax3.set_title('Recovered Speech (Output)', color='#58a6ff', fontsize=11, fontweight='bold')
    ax3.set_xlabel('Time (s)')
    ax3.grid(True, alpha=0.3)

    # ── Row 2: Spectrograms ───────────────────────────────
    def plot_spec(ax, mag, title, cmap='magma'):
        db = librosa.amplitude_to_db(mag, ref=np.max)
        img = librosa.display.specshow(db, sr=sr, hop_length=hop_length,
                                       x_axis='time', y_axis='hz', ax=ax, cmap=cmap)
        ax.set_title(title, color='white', fontsize=11, fontweight='bold')
        ax.set_xlabel('Time (s)'); ax.set_ylabel('Frequency (Hz)')
        plt.colorbar(img, ax=ax, format='%+2.0f dB')

    ax4 = fig.add_subplot(3, 3, 4)
    plot_spec(ax4, orig_mag, 'Spectrogram: Noisy Input', cmap='inferno')

    ax5 = fig.add_subplot(3, 3, 5)
    plot_spec(ax5, clean_mag, 'Spectrogram: After Wiener Filter', cmap='viridis')

    ax6 = fig.add_subplot(3, 3, 6)
    diff = orig_mag - clean_mag
    plot_spec(ax6, np.abs(diff), 'Noise Removed (Difference)', cmap='Reds')

    # ── Row 3: Wiener Gain + SNR bar ─────────────────────
    ax7 = fig.add_subplot(3, 3, 7)
    freqs     = np.linspace(0, sr / 2, orig_mag.shape[0])
    avg_gain  = np.mean(clean_mag / (orig_mag + 1e-8), axis=1)
    ax7.plot(freqs, avg_gain, color='#d2a8ff', linewidth=1.2)
    ax7.fill_between(freqs, avg_gain, alpha=0.3, color='#d2a8ff')
    ax7.set_title('Average Wiener Gain vs Frequency', color='#d2a8ff', fontsize=11, fontweight='bold')
    ax7.set_xlabel('Frequency (Hz)'); ax7.set_ylabel('Gain')
    ax7.grid(True, alpha=0.3)

    ax8 = fig.add_subplot(3, 3, 8)
    bars   = ax8.bar(['Before\nFiltering', 'After\nFiltering'],
                     [snr_before, snr_after],
                     color=['#f85149', '#3fb950'], width=0.4, edgecolor='white', linewidth=0.5)
    for bar, val in zip(bars, [snr_before, snr_after]):
        ax8.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.3,
                 f'{val:.1f} dB', ha='center', va='bottom',
                 color='white', fontweight='bold', fontsize=12)
    ax8.set_title('SNR Improvement', color='white', fontsize=11, fontweight='bold')
    ax8.set_ylabel('SNR (dB)')
    ax8.grid(True, alpha=0.3, axis='y')

    ax9 = fig.add_subplot(3, 3, 9)
    ax9.axis('off')
    summary = (
        f"  PROJECT SUMMARY\n"
        f"  ─────────────────────────────\n\n"
        f"  Method:     STFT + Wiener Filter\n"
        f"  Sample Rate: {sr} Hz\n"
        f"  FFT Size:    {n_fft} bins\n"
        f"  Hop Length:  {hop_length} samples\n\n"
        f"  SNR Before: {snr_before:.2f} dB\n"
        f"  SNR After:  {snr_after:.2f} dB\n"
        f"  Improvement: +{snr_after - snr_before:.2f} dB\n\n"
        f"  Application: Hearing Aids, Zoom/Teams,\n"
        f"  Cochlear Implants, Smart Speakers"
    )
    ax9.text(0.05, 0.95, summary, transform=ax9.transAxes,
             fontsize=10, verticalalignment='top',
             fontfamily='monospace', color='#e6edf3',
             bbox=dict(boxstyle='round', facecolor='#161b22', edgecolor='#30363d', alpha=0.8))

    plt.suptitle('Real-Time Audio Source Separation for Hearing Aids\n'
                 'STFT + Wiener Filter | Signal Processing Project',
                 color='white', fontsize=14, fontweight='bold', y=1.01)

    plt.tight_layout()
    plt.savefig('audio_separation_results.png',
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.show()
    print("\n[INFO] Plot saved as audio_separation_results.png")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 55)
    print("  Audio Source Separation — Hearing Aid System")
    print("=" * 55)

    # ── Load signals ──
    # To use your own files:
    #   speech, noise = load_or_generate("your_speech.mp3", "your_noise.mp3")
    speech, noise = load_or_generate()

    # ── Mix ──
    noisy = mix_signals(speech, noise, noise_scale=NOISE_SCALE)

    # ── Wiener filter ──
    cleaned, orig_mag, clean_mag, noise_power = wiener_filter(noisy)

    # ── SNR ──
    min_len    = min(len(speech), len(noisy), len(cleaned))
    snr_before = compute_snr(speech[:min_len], noisy[:min_len])
    snr_after  = compute_snr(speech[:min_len], cleaned[:min_len])

    print(f"\n  SNR Before Filtering : {snr_before:.2f} dB")
    print(f"  SNR After  Filtering : {snr_after:.2f} dB")
    print(f"  Improvement          : +{snr_after - snr_before:.2f} dB\n")

    # ── Save audio ──
    sf.write('noisy_input.wav',  noisy[:min_len],   SR)
    sf.write('clean_output.wav', cleaned[:min_len], SR)
    print("  Audio saved: noisy_input.wav, clean_output.wav")

    # ── Plot ──
    plot_results(speech[:min_len], noisy[:min_len], cleaned[:min_len],
                 SR, N_FFT, HOP_LENGTH,
                 orig_mag, clean_mag, noise_power,
                 snr_before, snr_after)

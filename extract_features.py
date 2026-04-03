import os
import numpy as np
import librosa
from tqdm import tqdm

def trim_silence(audio: np.ndarray, threshold: float = 0.01, frame_size: int = 512) -> np.ndarray:
    """
    Trim silence from the start and end of an audio signal.

    Args:
        audio: 1-D numpy float array of audio samples
        threshold: Energy threshold below which a frame is considered silent (default: 0.01)
        frame_size: Number of samples per frame for energy calculation (default: 512)

    Returns:
        Trimmed 1-D numpy float array with leading/trailing silence removed
    """
    if len(audio) == 0:
        return audio

    # Calculate RMS energy for each frame
    num_frames = len(audio) // frame_size
    if num_frames == 0:
        return audio if np.sqrt(np.mean(audio ** 2)) >= threshold else np.array([])

    frames = audio[:num_frames * frame_size].reshape(num_frames, frame_size)
    rms_energy = np.sqrt(np.mean(frames ** 2, axis=1))

    # Find frames above the threshold
    active_frames = np.where(rms_energy >= threshold)[0]
    if len(active_frames) == 0:
        return np.array([])  # Entire signal is silence

    # Convert frame indices back to sample indices

    start_sample = active_frames[0] * frame_size
    end_sample = (active_frames[-1] + 1) * frame_size
    return audio[start_sample:end_sample]

def feature_extract():
    for d in tqdm(os.listdir('data')):
        for tag in ['train', 'val']:
            os.makedirs(os.path.join('features', d, tag), exist_ok=True)
            files = os.listdir(os.path.join('data', d, tag))

            for filename in files:
                if os.path.exists(os.path.join('features', d, tag, filename[:-4]+'.np')):
                    continue

                try:
                    music, sr= librosa.load(os.path.join('data', d, tag, filename), sr = 44100)
                    music_norm = (music**2).mean()**0.5
                    music = 0.1 * music / music_norm
                    music = np.clip(music, -1.0, 1.0)
                    trimmed_sound = trim_silence(music)
                    mfccs = librosa.feature.mfcc(y=trimmed_sound, sr=sr)
                    aver = np.mean(mfccs, axis = 1)
                    feature = aver.reshape(20)
                    feature.astype('float32').tofile(os.path.join('features', d, tag, filename[:-4]+'.np'))
                except Exception as e:
                    print(f"Error processing {filename}: {e}")
        
def main():
    feature_extract()
    
main()
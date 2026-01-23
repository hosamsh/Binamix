# Imports
import pandas as pd
import librosa
import soundfile as sf
from binamix.sadie_utilities import *

# Configure Audio path and SADIE Subject Data
audio_path = "./audio/musdb18_samples/"
output_path = "./output/"
song_id = "Angels In Amplifiers - I'm Alright" 
speaker_layout = "5.1.4" # Options none, 5.1, 7.1, 7.1.4, 5.1.4 etc... run surround.supported_layouts() to see all supported layouts

# Load the audio files
bass, sr = librosa.load(f"{audio_path}{song_id}/bass.wav", sr=44100, mono=True, duration=10)
drums, sr = librosa.load(f"{audio_path}{song_id}/drums.wav", sr=44100, mono=True, duration=10)
other, sr = librosa.load(f"{audio_path}{song_id}/other.wav", sr=44100, mono=True, duration=10)
vocals, sr = librosa.load(f"{audio_path}{song_id}/vocals.wav", sr=44100, mono=True, duration=10)

# Setup your mix parameters

# Level         0 - 1     
# Reverb        0 - 1
# Azimuth       0 - 360 (anti-clockwise) but also accepts negative values
# Elevation     0 - 360  but also accepts negative values

track1 = TrackObject(name="bass", azimuth=5, elevation=0, level=0.7, reverb=0.0, audio=bass)
track2 = TrackObject(name="drums", azimuth=327, elevation=0, level=0.68, reverb=0.3 , audio=drums)
track3 = TrackObject(name="other", azimuth=90, elevation=15, level=0.50, reverb=0.1 , audio=other)
track4 = TrackObject(name="vocals", azimuth=24, elevation=5, level=0.9, reverb=0.2, audio=vocals)

# Place all TrackObject tracks in an array for mixdown
tracks = [track1, track2, track3, track4]

# Mix the tracks in the desired surround format
surround_output, channel_gains = mix_tracks_surround(tracks, sr, speaker_layout, reverb_type="1", verbose=True, plots=False)

# -----------------------------------------------------

# Optional: Save the output
sf.write(f"{output_path}{song_id}_layout={speaker_layout}_surround_mixture.wav", surround_output.T, sr)


# Optional: Write track mix parameters to a csv file
channel_layout_data = surround.get_channel_angles(speaker_layout)
channel_names = []

# create array of channel names in presentation order
for i in range(len(channel_layout_data)):
    channel_name = channel_layout_data[i].name
    channel_names.append(channel_name)

df = pd.DataFrame([
    ({
        'name': track.name,
        'azimuth': track.azimuth,
        'elevation': track.elevation,
        'level': track.level,
        'reverb': track.reverb,
        'surround_format': speaker_layout,
        **{channel_names[j]: channel_gains[i][j] for j in range(len(channel_names))},
        'audio_path': f"{audio_path}{song_id}/{track.name}.wav",
    })
    for i, track in enumerate(tracks)
])

df.to_csv(f"{output_path}{song_id}_layout={speaker_layout}_surround_mixture.csv", index=False)

# -----------------------------------------------------

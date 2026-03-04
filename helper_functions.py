# Normalization (remove harakat, tatweel)
import os
import json
from datasets import load_dataset
import soundfile as sf
import re
import numpy as np
import io
import torch
import lightning.pytorch as pl
from nemo.collections import asr as nemo_asr
from pytorch_lightning.callbacks import ModelCheckpoint
from nemo.utils import logging
from omegaconf import OmegaConf, open_dict
import yaml

#-------------------------------------------
# normalization functions
#-------------------------------------------

arabic_diacritics = re.compile("""
                             ّ    | # Shadda
                             َ    | # Fatha
                             ً    | # Tanwin Fath
                             ُ    | # Damma
                             ٌ    | # Tanwin Damm
                             ِ    | # Kasra
                             ٍ    | # Tanwin Kasr
                             ْ    | # Sukun
                             ـ     # Tatweel
                         """, re.VERBOSE)

def normalize_arabic(text):
    return re.sub(arabic_diacritics, '', text).strip()


# -------------------------------------------
# Exporting dataset splits to audio files and creating manifests
# -------------------------------------------

def export_split(ds, split_name, output_dir, max_items=None):
    """Export dataset split to audio files and create manifest"""
    os.makedirs(output_dir, exist_ok=True)
    manifest = []
    print(f"Processing {split_name} split...")
    
    for idx, item in enumerate(ds[split_name]):
        if max_items and idx >= max_items:
            break
        
        try:
            # Handle different audio formats
            audio_data = item["audio"]
            
            if isinstance(audio_data, dict):
                if "array" in audio_data and "sampling_rate" in audio_data:
                    samples = np.array(audio_data["array"], dtype=np.float32)
                    sr = audio_data["sampling_rate"]
                elif "bytes" in audio_data:
                    audio_bytes = audio_data["bytes"]
                    samples, sr = sf.read(io.BytesIO(audio_bytes))
                    samples = np.array(samples, dtype=np.float32)
                elif "path" in audio_data:
                    samples, sr = sf.read(audio_data["path"])
                    samples = np.array(samples, dtype=np.float32)
                else:
                    print(f"Unknown audio dict format for item {idx}: {audio_data.keys()}")
                    continue
            elif isinstance(audio_data, (bytes, io.BytesIO)):
                if isinstance(audio_data, bytes):
                    audio_buffer = io.BytesIO(audio_data)
                else:
                    audio_buffer = audio_data
                    audio_buffer.seek(0)
                
                samples, sr = sf.read(audio_buffer)
                samples = np.array(samples, dtype=np.float32)
            else:
                samples, sr = sf.read(audio_data)
                samples = np.array(samples, dtype=np.float32)
            
            # Get text and normalize
            text = normalize_arabic(item["text"])
            
            # Calculate duration
            duration = item.get("duration", len(samples) / sr)
            reciter = item.get("reciter", "unknown")

            # Create filename and save
            fname = f"{reciter}_{split_name}_{idx:06d}.wav"
            fpath = os.path.join(output_dir, fname)

            # Save audio file
            sf.write(fpath, samples, sr)

            manifest.append({
                "audio_filepath": fpath,
                "duration": duration,
                "text": text
            })
            
            if idx % 100 == 0:
                print(f"Processed {idx + 1} items...")
                
        except Exception as e:
            print(f"Error processing item {idx}: {e}")
            continue

    print(f"Successfully processed {len(manifest)} items for {split_name}")
    return manifest


def save_manifest(manifest, filepath):
    """Save manifest in NeMo JSON format (one JSON object per line)"""
    with open(filepath, 'w', encoding='utf-8') as f:
        for entry in manifest:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    print(f"Saved manifest to {filepath}")
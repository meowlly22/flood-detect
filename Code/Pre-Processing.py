import subprocess 
from subprocess import PIPE
import rasterio
import json
import glob 
import pandas as pd
import os
import cv2
import tensorflow as tf

print(tf.__version__)
print(tf.config.list_physical_devices('GPU'))

def check_empty_img(url, prefix):
    # Checking if the first band is empty
    file_path = os.path.join(url, prefix + '_B01.tif')
    if not os.path.exists(file_path):
        return True
    
    image = cv2.imread(file_path, 0)
    if image is None: return True
    if cv2.countNonZero(image) == 0:
        return True
    return False

def stack_bands(path, prefix):
    print("Stacking bands for", os.path.join(path, prefix))
    band_list = [f"{prefix}_B02.tif", f"{prefix}_B03.tif", f"{prefix}_B04.tif", f"{prefix}_B08.tif"]
    if not all(os.path.exists(os.path.join(path, b)) for b in band_list):
        print(f"Skipping {prefix}: Missing one or more required Sentinel-2 bands")
        return
        
    try:
        # Read metadata of first file
        with rasterio.open(os.path.join(path, band_list[0])) as src0:
            meta = src0.meta

        # Update meta to reflect the number of layers
        meta.update(count = len(band_list))

        stack_path = os.path.join(path, f"{prefix}_stack.tif")
        # Read each layer and write it to stack
        with rasterio.open(stack_path, 'w', **meta) as dst:
            for id, layer in enumerate(band_list, start=1):
                with rasterio.open(os.path.join(path, layer)) as src1:
                    dst.write_band(id, src1.read(1))
    except Exception as e:
        print(f"Error stacking {prefix}: {e}")
        pass

def process_all():
    rootdir = 'SEN12FLOOD'
    s2list_path = os.path.join(rootdir, 'S2list.json')
    
    if not os.path.exists(s2list_path):
        print("S2list.json not found")
        return
        
    s2list = json.load(open(s2list_path, 'r'))
    processed_count = 0
    
    for folder_id, scenes in s2list.items():
            if folder_id == 'count': continue
            if not isinstance(scenes, dict): continue
            
            for scene_id, scene_info in scenes.items():
                if scene_id == 'count': continue
                if not isinstance(scene_info, dict): continue
            
            # Check if filename prefix is present
            prefix = scene_info.get('filename')
            if not prefix: continue
            
            folder_path = os.path.join(rootdir, folder_id)
            if not os.path.exists(folder_path): continue
            
            empty = check_empty_img(folder_path, prefix)
            if empty:
                print(f"The images inside {folder_path} for {prefix} are empty or missing.")
            else:
                stack_bands(folder_path, prefix)
                processed_count += 1
                
    print(f"The number of scenes processed = {processed_count}")

if __name__ == '__main__':
    # run from Code dir
    process_all()

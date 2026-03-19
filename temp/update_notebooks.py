import json

def update_preprocessing():
    with open('Code/Pre-Processing.ipynb', 'r') as f:
        nb = json.load(f)
        
    code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    
    # Imports
    code_cells[0]['source'] = [
        "import subprocess \n",
        "from subprocess import PIPE\n",
        "import rasterio\n",
        "import json\n",
        "import glob \n",
        "import pandas as pd\n",
        "import os\n",
        "\n",
        "import cv2"
    ]
    
    # check_empty_img
    code_cells[1]['source'] = [
        "def check_empty_img(url, prefix):\n",
        "    # Checking if the first band is empty\n",
        "    file_path = os.path.join(url, prefix + '_B01.tif')\n",
        "    if not os.path.exists(file_path):\n",
        "        return True\n",
        "    \n",
        "    image = cv2.imread(file_path, 0)\n",
        "    if image is None: return True\n",
        "    if cv2.countNonZero(image) == 0:\n",
        "        return True\n",
        "    return False"
    ]
    
    # stack_bands
    code_cells[2]['source'] = [
        "def stack_bands(path, prefix):\n",
        "    band_list = [f\"{prefix}_B02.tif\", f\"{prefix}_B03.tif\", f\"{prefix}_B04.tif\", f\"{prefix}_B08.tif\"]\n",
        "    try:\n",
        "        # Read metadata of first file\n",
        "        with rasterio.open(os.path.join(path, band_list[0])) as src0:\n",
        "            meta = src0.meta\n",
        "\n",
        "        # Update meta to reflect the number of layers\n",
        "        meta.update(count = len(band_list))\n",
        "\n",
        "        stack_path = os.path.join(path, f\"{prefix}_stack.tif\")\n",
        "        # Read each layer and write it to stack\n",
        "        with rasterio.open(stack_path, 'w', **meta) as dst:\n",
        "            for id, layer in enumerate(band_list, start=1):\n",
        "                with rasterio.open(os.path.join(path, layer)) as src1:\n",
        "                    dst.write_band(id, src1.read(1))\n",
        "    except Exception as e:\n",
        "        print(f\"Error stacking {prefix}: {e}\")"
    ]
    
    # Overwrite product_name and remove_empty_folders and label which we don't strictly need now 
    code_cells[3]['source'] = ["# Product name, remove empty folders, label functions no longer needed for new flattened layout implementation"]
    code_cells[4]['source'] = [""]
    code_cells[5]['source'] = [""]
    
    # Create flist / loading data
    code_cells[6]['source'] = [
        "rootdir = '../SEN12FLOOD'\n",
        "s2list_path = os.path.join(rootdir, 'S2list.json')\n",
        "s2list = json.load(open(s2list_path, 'r'))\n",
        "print(\"Loaded S2list.json metadata\")"
    ]
    
    # Process
    code_cells[8]['source'] = [
        "processed_count = 0\n",
        "for folder_id, scenes in s2list.items():\n",
        "    if folder_id == 'count': continue\n",
        "    \n",
        "    for scene_id, scene_info in scenes.items():\n",
        "        if scene_id == 'count': continue\n",
        "        prefix = scene_info.get('filename')\n",
        "        if not prefix: continue\n",
        "        \n",
        "        folder_path = os.path.join(rootdir, folder_id)\n",
        "        if not os.path.exists(folder_path): continue\n",
        "        \n",
        "        empty = check_empty_img(folder_path, prefix)\n",
        "        if empty:\n",
        "            pass # previously removed folder, but now we just skip\n",
        "        else:\n",
        "            stack_bands(folder_path, prefix)\n",
        "            processed_count += 1\n",
        "            \n",
        "print(f\"Finished processing. Stacks requested: {processed_count}\")"
    ]
    
    # End counting
    code_cells[9]['source'] = ["# Pre-processing finished."]

    with open('Code/Pre-Processing.ipynb', 'w') as f:
        json.dump(nb, f, indent=1)

def update_modelling():
    with open('Code/modelling.ipynb', 'r') as f:
        nb = json.load(f)
        
    code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    
    # cell 0
    code_cells[0]['source'] = [
        "import os\n",
        "import json\n",
        "import rasterio\n",
        "import pandas as pd\n",
        "import numpy as np\n",
        "import cv2\n",
        "import matplotlib.pyplot as plt\n",
        "import seaborn as sns\n",
        "from sklearn.model_selection import train_test_split\n",
        "\n",
        "import tensorflow as tf\n",
        "import keras\n",
        "from keras.models import Sequential\n",
        "from keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout\n",
        "from keras.optimizers import Adam\n"
    ]
    
    # cell 1 (image_label, product_name, load_data)
    code_cells[1]['source'] = [
        "def load_data():\n",
        "    data = [] \n",
        "    images = []\n",
        "    labels = []\n",
        "    \n",
        "    rootdir = '../SEN12FLOOD'\n",
        "    s2list_path = os.path.join(rootdir, 'S2list.json')\n",
        "    \n",
        "    if not os.path.exists(s2list_path):\n",
        "        print(\"S2list.json not found\")\n",
        "        return np.array([]), np.array([])\n",
        "        \n",
        "    s2list = json.load(open(s2list_path, 'r'))\n",
        "    processed_count = 0\n",
        "    \n",
        "    for folder_id, scenes in s2list.items():\n",
        "        if folder_id == 'count': continue\n",
        "        \n",
        "        for scene_id, scene_info in scenes.items():\n",
        "            if scene_id == 'count': continue\n",
        "            prefix = scene_info.get('filename')\n",
        "            if not prefix: continue\n",
        "            \n",
        "            folder_path = os.path.join(rootdir, folder_id)\n",
        "            stack_path = os.path.join(folder_path, f\"{prefix}_stack.tif\")\n",
        "            \n",
        "            if not os.path.exists(stack_path):\n",
        "                continue\n",
        "                \n",
        "            try:\n",
        "                image = cv2.imread(stack_path)\n",
        "                if image is None: continue\n",
        "                label_bool = scene_info.get(\"FLOODING\", False)\n",
        "                label = 1 if label_bool else 0\n",
        "                \n",
        "                images.append(image)\n",
        "                labels.append(label)\n",
        "                processed_count += 1\n",
        "            except Exception as e:\n",
        "                print(f\"Error loading {stack_path}: {e}\")\n",
        "                pass\n",
        "        \n",
        "    print(f\"Total number of samples loaded = {processed_count}\")\n",
        "    images = np.array(images, dtype='float32')\n",
        "    labels = np.array(labels, dtype='int32')\n",
        "    return images, labels\n"
    ]
    
    # cell 2 (imagelist population) -> not needed
    code_cells[2]['source'] = ["# Deprecated imagelist"]
    
    # cell 3 
    code_cells[3]['source'] = [
        "images, labels = load_data()\n",
        "train_images, test_images, train_labels, test_labels = train_test_split(\n",
        "    images, labels, test_size=0.2, random_state=42, stratify=labels) if len(images) > 0 else ([], [], [], [])\n"
    ]
    
    code_cells[4]['source'] = ["# Deprecated testing imagelist"]
    code_cells[5]['source'] = ["# Deprecated test load_data()"]
    
    # cell 6 (exploration)
    code_cells[6]['source'] = [
        "if len(images) > 0:\n",
        "    (unique, counts) = np.unique(test_labels, return_counts=True)\n",
        "    print(f\"The number of images in the test dataset containing flooded areas is {counts[1] if len(counts)>1 else 0}\\n\")\n",
        "    print(f\"While the number of images clean from floods is {counts[0] if len(counts)>0 else 0}\")\n"
    ]
    
    code_cells[7]['source'] = [
        "if len(images) > 0:\n",
        "    (unique, counts) = np.unique(train_labels, return_counts=True)\n",
        "    print(f\"The number of images in the train dataset containing flooded areas is {counts[1] if len(counts)>1 else 0}\\n\")\n",
        "    print(f\"While the number of images clean from floods is {counts[0] if len(counts)>0 else 0}\")\n"
    ]
    
    # cell 8 is imports again, ignore it
    code_cells[8]['source'] = ["# Imports handled in first cell"]
    
    with open('Code/modelling.ipynb', 'w') as f:
        json.dump(nb, f, indent=1)

if __name__ == '__main__':
    update_preprocessing()
    update_modelling()

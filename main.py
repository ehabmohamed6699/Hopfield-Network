import os
import numpy as np
from PIL import Image
from model import Hopfield
import matplotlib.pyplot as plt

def load_and_flatten_images(folder_path):
    """
    Reads all images from a directory, converts them to 
    numpy arrays, and flattens them.
    """
    flattened_images = []
    
    # Check if directory exists
    if not os.path.exists(folder_path):
        print(f"Warning: Folder {folder_path} not found.")
        return flattened_images

    # Iterate through files in the folder
    for filename in os.listdir(folder_path):
        # Filter for common image extensions
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            img_path = os.path.join(folder_path, filename)
            try:
                # Open image and convert to grayscale ('L') or RGB ('RGB')
                with Image.open(img_path) as img:
                    # Convert to numpy array
                    img_array = np.array(img)
                    
                    # Flatten the array (converts shape from [H, W] to [H*W])
                    flat_img = img_array.flatten()
                    
                    flattened_images.append(flat_img)
            except Exception as e:
                print(f"Could not process {filename}: {e}")
                
    return flattened_images

all_data = np.array(load_and_flatten_images('./data')).astype(np.int16)
all_data = all_data - 128


model = Hopfield()
model.fit(all_data)

fig, axs = plt.subplots(4, 5, squeeze=False)
for i in range(4):
    for j in range(5):
        state = model.predict_single()
        axs[i, j].imshow(np.reshape((state+1)*127, (28,28)).astype(np.uint8))
        axs[i, j].axis('off')
        axs[i, j].set_title(f'Test {(i*5)+j+1}')
        
plt.show()
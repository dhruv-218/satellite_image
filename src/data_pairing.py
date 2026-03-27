import os
import glob
from PIL import Image
from tqdm import tqdm

def create_paired_dataset(hr_dir, lr_dir, scale_factor=4):
    """
    Reads high-resolution images from hr_dir, downsamples them by scale_factor
    to create low-resolution images, and saves them to lr_dir.
    """
    os.makedirs(lr_dir, exist_ok=True)
    
    # We look for .tif files, but PIL can open them
    hr_images = glob.glob(os.path.join(hr_dir, '*.tif'))
    
    if not hr_images:
        print(f"No .tif images found in {hr_dir}")
        return
        
    print(f"Found {len(hr_images)} HR images. Generating LR images with scale factor {scale_factor}x...")
    
    for hr_path in tqdm(hr_images, desc="Generating LR Pairs"):
        filename = os.path.basename(hr_path)
        lr_path = os.path.join(lr_dir, filename)
        
        try:
            with Image.open(hr_path) as img:
                # Calculate new dimensions
                w, h = img.size
                new_w = w // scale_factor
                new_h = h // scale_factor
                
                # Downsample using absolute bicubic interpolation (standard for SR evaluation)
                lr_img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
                
                # Optionally, we could upsample it back to the original size here
                # if we want the network to only learn the residual, but usually
                # for models like SRGAN/ESRGAN, the input is the small LR image.
                
                lr_img.save(lr_path)
        except Exception as e:
            print(f"Failed to process {filename}: {e}")

if __name__ == '__main__':
    DATA_DIR = '../data' # Assuming run from src/
    HR_DIR = os.path.join(DATA_DIR, 'hr')
    LR_DIR = os.path.join(DATA_DIR, 'lr')
    
    # Run from the root of the project usually, so let's use absolute or relative to cwd
    HR_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'hr'))
    LR_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'lr'))
    
    # Example scale factor of 4 (e.g., 10m/px to 40m/px)
    create_paired_dataset(HR_DIR, LR_DIR, scale_factor=4)
    print("Dataset pairing complete.")

import os
import numpy as np
from PIL import Image
from tqdm import tqdm

def generate_synthetic_data(output_dir, num_images=50, size=(256, 256)):
    """Generates synthetic HR 'satellite-like' images."""
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Generating {num_images} synthetic images...")
    for i in tqdm(range(num_images)):
        # Generate some noise that looks vaguely like terrain
        base_color = np.random.randint(50, 150, size=(3,))
        img_data = np.random.normal(loc=base_color, scale=20, size=(size[0], size[1], 3))
        img_data = np.clip(img_data, 0, 255).astype(np.uint8)
        
        # Add some random shapes (e.g. fields/buildings)
        for _ in range(np.random.randint(5, 15)):
            x, y = np.random.randint(0, size[0]), np.random.randint(0, size[1])
            w, h = np.random.randint(10, 50), np.random.randint(10, 50)
            shape_color = np.random.randint(0, 256, size=(3,))
            img_data[max(0, x):min(size[0], x+w), max(0, y):min(size[1], y+h)] = shape_color
            
        img = Image.fromarray(img_data)
        img.save(os.path.join(output_dir, f'synthetic_{i:04d}.tif'))
        
if __name__ == '__main__':
    # Save to data/hr
    output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'hr'))
    generate_synthetic_data(output_dir, num_images=32)

import os
import argparse
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from models import Generator
import math

def load_image(image_path, scale_factor=4):
    """Loads an image and prepares it for the Generator."""
    image = Image.open(image_path).convert('RGB')
    
    # Optional: we resize our image so dimensions are divisible by the scale factor
    # For a real pipeline, padding or exact sizing based on input might be better.
    w, h = image.size
    new_w = (w // scale_factor) * scale_factor
    new_h = (h // scale_factor) * scale_factor
    image = image.resize((new_w, new_h), Image.Resampling.BICUBIC)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    # Add batch dimension: [1, C, H, W]
    return transform(image).unsqueeze(0)

def save_image(tensor, output_path):
    """Saves the output tensor as an image."""
    # Convert from [-1, 1] range to [0, 1] range (handled by generator output implicitly now)
    image = tensor.cpu().detach().squeeze(0) # Remove batch dimension
    image = image.clamp(0, 1) # Ensure valid range
    image = transforms.ToPILImage()(image)
    image.save(output_path)

def calculate_psnr(img1, img2):
    """Calculates Peak Signal-to-Noise Ratio (PSNR) between two PyTorch float32 tensors [0, 1]."""
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    pixel_max = 1.0 # Max value given [0, 1] range
    return 20 * math.log10(pixel_max / math.sqrt(mse))

@torch.no_grad()
def infer(model_path, input_image_path, output_image_path, scale_factor=4, target_image_path=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    generator = Generator(scale_factor=scale_factor).to(device)
    
    if os.path.exists(model_path):
        # We handle weights trained on CPU or GPU seamlessly
        generator.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        print(f"Loaded weights from {model_path}")
    else:
        print(f"Warning: Model path '{model_path}' not found. Using untrained weights.")
        
    generator.eval()
    
    # Load and process image
    input_tensor = load_image(input_image_path, scale_factor).to(device)
    print(f"Input shape: {input_tensor.shape}")
    
    # Generate High-Res Image
    output_tensor = generator(input_tensor)
    print(f"Output shape: {output_tensor.shape}")
    
    # Evaluate PSNR if target provided
    if target_image_path:
        # Load exactly as load_image, but target image should be exactly scale_factor times larger
        target_tensor = load_image(target_image_path, scale_factor=1).to(device) # We don't resize HR down
        
        # Center crop target to match output size in case of small mismatches
        _, _, h, w = output_tensor.shape
        target_tensor = transforms.CenterCrop((h, w))(target_tensor)
        
        psnr = calculate_psnr(output_tensor, target_tensor)
        print(f"Evaluation - PSNR: {psnr:.2f} dB")
    
    # Save Image
    save_image(output_tensor, output_image_path)
    print(f"Enhanced image saved to {output_image_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Satellite Image SRGAN Inference")
    parser.add_argument('--model', type=str, required=True, help="Path to the trained generator model (.pth)")
    parser.add_argument('--input', type=str, required=True, help="Path to the low-resolution input image")
    parser.add_argument('--output', type=str, required=True, help="Path to save the enhanced high-resolution image")
    parser.add_argument('--scale', type=int, default=4, help="Upscaling factor (default: 4)")
    parser.add_argument('--target', type=str, default=None, help="Optional path to true high-resolution image for PSNR evaluation")
    
    args = parser.parse_args()
    
    infer(args.model, args.input, args.output, args.scale, args.target)

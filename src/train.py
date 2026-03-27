import os
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset import SatelliteDataset
from models import Generator, Discriminator
from loss import GeneratorLoss
from torchvision import transforms
from PIL import Image

# Hyperparameters
EPOCHS = 100
BATCH_SIZE = 16 # Adjust based on GPU memory
LR_GEN = 1e-4
LR_DISC = 1e-4
B1 = 0.9 # Adam beta1
B2 = 0.999 # Adam beta2
SCALE_FACTOR = 4
CHECKPOINT_DIR = 'checkpoints'
SAMPLES_DIR = 'samples'

def save_image(tensor, filename):
    # tensor is expected to be [C, H, W] in [0, 1] range
    image = tensor.cpu().detach()
    image = image.clamp(0, 1) # Ensure values are within [0, 1]
    image = transforms.ToPILImage()(image)
    image.save(filename)

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    
    # Dataset and DataLoader
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    
    # For training, applying some basic augmentations to HR and then generating LR on the fly
    # is often better, but for this basic setup we rely on pre-generated pairs.
    # The transforms here scale to [0,1]
    hr_transform = transforms.Compose([
        transforms.Resize((256, 256)), # Ensure fixed size for batching
        transforms.ToTensor()
    ])
    
    lr_transform = transforms.Compose([
        transforms.Resize((256 // SCALE_FACTOR, 256 // SCALE_FACTOR)), 
        transforms.ToTensor()
    ])
    
    dataset = SatelliteDataset(root_dir=data_dir, lr_transform=lr_transform, hr_transform=hr_transform)
    
    if len(dataset) == 0:
        print("Dataset is empty. Please run data_acquisition.py and data_pairing.py first.")
        return
        
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    print(f"Loaded {len(dataset)} pairs.")
    
    # Models
    generator = Generator(scale_factor=SCALE_FACTOR).to(device)
    discriminator = Discriminator().to(device)
    
    # Loss Network
    criterion_g = GeneratorLoss().to(device)
    
    # Optimizers
    opt_g = optim.Adam(generator.parameters(), lr=LR_GEN, betas=(B1, B2))
    opt_d = optim.Adam(discriminator.parameters(), lr=LR_DISC, betas=(B1, B2))
    
    # Track losses
    best_loss = float('inf')
    
    print("Starting Training Loop...")
    for epoch in range(EPOCHS):
        generator.train()
        discriminator.train()
        
        running_d_loss = 0.0
        running_g_loss = 0.0
        
        loop = tqdm(dataloader, desc=f"Epoch [{epoch+1}/{EPOCHS}]")
        
        for i, batch in enumerate(loop):
            real_lr = batch['lr'].to(device)
            real_hr = batch['hr'].to(device)
            
            # --- Train Discriminator ---
            # Maximize log(D(x)) + log(1 - D(G(z)))
            
            # Real images
            real_labels = torch.ones((real_hr.size(0), 1)).to(device)
            d_real_out = discriminator(real_hr)
            # Binary Cross Entropy Loss for real
            loss_d_real = nn.BCELoss()(d_real_out, real_labels)
            
            # Fake images
            fake_hr = generator(real_lr)
            fake_labels = torch.zeros((real_hr.size(0), 1)).to(device)
            d_fake_out = discriminator(fake_hr.detach()) # Detach for D update
            loss_d_fake = nn.BCELoss()(d_fake_out, fake_labels)
            
            loss_d = loss_d_real + loss_d_fake
            
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()
            
            # --- Train Generator ---
            # Minimize Perceptual + Adversarial + Content losses
            opt_g.zero_grad()
            
            # Re-evaluate D on fake images (labels flipped for G training)
            d_fake_out_for_g = discriminator(fake_hr)
            
            loss_g, img_loss, adv_loss, per_loss = criterion_g(d_fake_out_for_g, fake_hr, real_hr)
            
            loss_g.backward()
            opt_g.step()
            
            running_d_loss += loss_d.item()
            running_g_loss += loss_g.item()
            
            loop.set_postfix(
                D_Loss=loss_d.item(), 
                G_Loss=loss_g.item(),
                Img_L=img_loss.item(),
                Adv_L=adv_loss.item(),
                Per_L=per_loss.item()
            )
            
        epoch_g_loss = running_g_loss / len(dataloader)
        
        # Save sample images every epoch
        if (epoch + 1) % 1 == 0:
            generator.eval()
            with torch.no_grad():
                # Take first batch item for visualization
                sample_lr = real_lr[0].unsqueeze(0)
                sample_fake_hr = generator(sample_lr)
                
                save_path_fake = os.path.join(SAMPLES_DIR, f"epoch_{epoch+1}_fake.png")
                save_path_real = os.path.join(SAMPLES_DIR, f"epoch_{epoch+1}_real.png")
                save_path_lr = os.path.join(SAMPLES_DIR, f"epoch_{epoch+1}_lr.png")
                
                save_image(sample_fake_hr[0], save_path_fake)
                save_image(real_hr[0], save_path_real)
                save_image(real_lr[0], save_path_lr)
        
        # Checkpointing
        if epoch_g_loss < best_loss or (epoch + 1) % 10 == 0:
            best_loss = epoch_g_loss
            torch.save(generator.state_dict(), os.path.join(CHECKPOINT_DIR, f"generator_epoch_{epoch+1}.pth"))
            torch.save(discriminator.state_dict(), os.path.join(CHECKPOINT_DIR, f"discriminator_epoch_{epoch+1}.pth"))
            print(f"Saved checkpoint to {CHECKPOINT_DIR}")

if __name__ == '__main__':
    # Need to import nn here since we used it in training loop
    import torch.nn as nn
    train()

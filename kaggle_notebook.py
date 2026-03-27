#!/usr/bin/env python
# ============================================================
# Satellite Image Super-Resolution GAN - Kaggle Notebook
# All code combined in one file/cell for easy Kaggle usage.
# ============================================================

# ── CELL 1: Install dependencies ────────────────────────────
import subprocess, sys

packages = [
    "torch",
    "torchvision",
    "tqdm",
    "Pillow",
    "numpy",
]

for pkg in packages:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", pkg])

# ── CELL 2: Imports & Setup ─────────────────────────────────
import os
import math
import glob
import ssl
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import vgg19

# Fix SSL issue on some environments (needed for VGG download)
ssl._create_default_https_context = ssl._create_unverified_context

# ── CELL 3: Hyperparameters ──────────────────────────────────
EPOCHS       = 100
BATCH_SIZE   = 16          # Lower (e.g. 8) if GPU OOM
LR_GEN       = 1e-4
LR_DISC      = 1e-4
B1, B2       = 0.9, 0.999
SCALE_FACTOR = 4
NUM_IMAGES   = 1000        # ← number of synthetic training images
HR_SIZE      = 256
LR_SIZE      = HR_SIZE // SCALE_FACTOR

DATA_DIR       = '/kaggle/working/data'
HR_DIR         = os.path.join(DATA_DIR, 'hr')
LR_DIR         = os.path.join(DATA_DIR, 'lr')
CHECKPOINT_DIR = '/kaggle/working/checkpoints'
SAMPLES_DIR    = '/kaggle/working/samples'

# ── CELL 4: Synthetic Data Generation ───────────────────────

def generate_synthetic_data(output_dir, num_images=NUM_IMAGES, size=(HR_SIZE, HR_SIZE)):
    """Generates synthetic HR 'satellite-like' images."""
    os.makedirs(output_dir, exist_ok=True)
    print(f"Generating {num_images} synthetic images in {output_dir} ...")
    for i in tqdm(range(num_images)):
        base_color = np.random.randint(50, 150, size=(3,))
        img_data = np.random.normal(loc=base_color, scale=20, size=(size[0], size[1], 3))
        img_data = np.clip(img_data, 0, 255).astype(np.uint8)

        # Add some random rectangular shapes (fields / buildings)
        for _ in range(np.random.randint(5, 15)):
            x, y = np.random.randint(0, size[0]), np.random.randint(0, size[1])
            w, h = np.random.randint(10, 50), np.random.randint(10, 50)
            shape_color = np.random.randint(0, 256, size=(3,))
            img_data[max(0, x):min(size[0], x+w),
                     max(0, y):min(size[1], y+h)] = shape_color

        img = Image.fromarray(img_data)
        img.save(os.path.join(output_dir, f'synthetic_{i:04d}.tif'))

print("▶ Generating synthetic HR images ...")
generate_synthetic_data(HR_DIR, num_images=NUM_IMAGES)

# ── CELL 5: Data Pairing (HR → LR) ──────────────────────────

def create_paired_dataset(hr_dir, lr_dir, scale_factor=4):
    """Downsamples HR images to create LR counterparts."""
    os.makedirs(lr_dir, exist_ok=True)
    hr_images = glob.glob(os.path.join(hr_dir, '*.tif'))
    if not hr_images:
        print(f"No .tif images found in {hr_dir}")
        return
    print(f"Found {len(hr_images)} HR images. Creating LR pairs (scale {scale_factor}x) ...")
    for hr_path in tqdm(hr_images, desc="Creating LR pairs"):
        filename = os.path.basename(hr_path)
        lr_path  = os.path.join(lr_dir, filename)
        try:
            with Image.open(hr_path) as img:
                w, h   = img.size
                lr_img = img.resize((w // scale_factor, h // scale_factor),
                                    Image.Resampling.BICUBIC)
                lr_img.save(lr_path)
        except Exception as e:
            print(f"Failed to process {filename}: {e}")

print("▶ Creating paired LR images ...")
create_paired_dataset(HR_DIR, LR_DIR, scale_factor=SCALE_FACTOR)

# ── CELL 6: Dataset ──────────────────────────────────────────

class SatelliteDataset(Dataset):
    def __init__(self, root_dir, lr_transform=None, hr_transform=None):
        self.hr_dir = os.path.join(root_dir, 'hr')
        self.lr_dir = os.path.join(root_dir, 'lr')
        self.image_filenames = [f for f in os.listdir(self.hr_dir) if f.endswith('.tif')]

        self.lr_transform = lr_transform or transforms.Compose([transforms.ToTensor()])
        self.hr_transform = hr_transform or transforms.Compose([transforms.ToTensor()])

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        name    = self.image_filenames[idx]
        hr_img  = Image.open(os.path.join(self.hr_dir, name)).convert('RGB')
        lr_img  = Image.open(os.path.join(self.lr_dir, name)).convert('RGB')
        return {'lr': self.lr_transform(lr_img), 'hr': self.hr_transform(hr_img)}

# ── CELL 7: Models ───────────────────────────────────────────

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
        )
    def forward(self, x):
        return x + self.block(x)


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels, up_scale):
        super().__init__()
        self.conv         = nn.Conv2d(in_channels, in_channels * up_scale ** 2, 3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(up_scale)
        self.prelu        = nn.PReLU()
    def forward(self, x):
        return self.prelu(self.pixel_shuffle(self.conv(x)))


class Generator(nn.Module):
    def __init__(self, scale_factor=4, num_residual_blocks=16):
        super().__init__()
        self.conv1      = nn.Conv2d(3, 64, 9, padding=4)
        self.prelu      = nn.PReLU()
        self.res_blocks = nn.Sequential(*[ResidualBlock(64) for _ in range(num_residual_blocks)])
        self.conv2      = nn.Conv2d(64, 64, 3, padding=1)
        self.bn2        = nn.BatchNorm2d(64)
        n_up            = int(math.log2(scale_factor))
        self.upsample   = nn.Sequential(*[UpsampleBlock(64, 2) for _ in range(n_up)])
        self.conv3      = nn.Conv2d(64, 3, 9, padding=4)
        self.tanh       = nn.Tanh()

    def forward(self, x):
        out1 = self.prelu(self.conv1(x))
        out  = self.bn2(self.conv2(self.res_blocks(out1))) + out1
        out  = self.conv3(self.upsample(out))
        return (self.tanh(out) + 1.0) / 2.0  # → [0, 1]


class DiscriminatorBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
    def forward(self, x):
        return self.block(x)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            DiscriminatorBlock(64,  64,  stride=2),
            DiscriminatorBlock(64,  128, stride=1),
            DiscriminatorBlock(128, 128, stride=2),
            DiscriminatorBlock(128, 256, stride=1),
            DiscriminatorBlock(256, 256, stride=2),
            DiscriminatorBlock(256, 512, stride=1),
            DiscriminatorBlock(512, 512, stride=2),
        )
        self.pool       = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        out = self.pool(self.net(x)).view(x.size(0), -1)
        return self.classifier(out)

# ── CELL 8: Loss ─────────────────────────────────────────────

class GeneratorLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCELoss()

        vgg = vgg19(pretrained=True)
        self.feature_extractor = nn.Sequential(*list(vgg.features.children())[:36])
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

    def forward(self, out_labels, out_images, target_images):
        adv_loss = self.bce_loss(out_labels, torch.ones_like(out_labels))

        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(out_images.device)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(out_images.device)
        gen_feat  = self.feature_extractor((out_images  - mean) / std)
        real_feat = self.feature_extractor((target_images - mean) / std)

        perc_loss  = self.mse_loss(gen_feat, real_feat)
        img_loss   = self.mse_loss(out_images, target_images)
        total_loss = img_loss + 1e-3 * adv_loss + 0.006 * perc_loss
        return total_loss, img_loss, adv_loss, perc_loss

# ── CELL 9: Training ─────────────────────────────────────────

def save_image(tensor, filepath):
    img = tensor.cpu().detach().clamp(0, 1)
    transforms.ToPILImage()(img).save(filepath)


def train():
    device = torch.device(
        'cuda' if torch.cuda.is_available() else
        'mps'  if torch.backends.mps.is_available() else 'cpu'
    )
    print(f"Using device: {device}")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(SAMPLES_DIR,    exist_ok=True)

    hr_transform = transforms.Compose([
        transforms.Resize((HR_SIZE, HR_SIZE)),
        transforms.ToTensor(),
    ])
    lr_transform = transforms.Compose([
        transforms.Resize((LR_SIZE, LR_SIZE)),
        transforms.ToTensor(),
    ])

    dataset    = SatelliteDataset(root_dir=DATA_DIR, lr_transform=lr_transform, hr_transform=hr_transform)
    if len(dataset) == 0:
        print("Dataset is empty – aborting training.")
        return

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                            num_workers=2, pin_memory=True)
    print(f"Loaded {len(dataset)} image pairs.")

    generator     = Generator(scale_factor=SCALE_FACTOR).to(device)
    discriminator = Discriminator().to(device)
    criterion_g   = GeneratorLoss().to(device)
    opt_g = optim.Adam(generator.parameters(),     lr=LR_GEN,  betas=(B1, B2))
    opt_d = optim.Adam(discriminator.parameters(), lr=LR_DISC, betas=(B1, B2))

    best_loss = float('inf')
    bce = nn.BCELoss()

    print("Starting training loop ...")
    for epoch in range(EPOCHS):
        generator.train()
        discriminator.train()
        running_d, running_g = 0.0, 0.0

        loop = tqdm(dataloader, desc=f"Epoch [{epoch+1}/{EPOCHS}]")
        for batch in loop:
            real_lr = batch['lr'].to(device)
            real_hr = batch['hr'].to(device)
            b       = real_hr.size(0)

            # ── Train Discriminator ──────────────────────────
            fake_hr     = generator(real_lr)
            real_labels = torch.ones(b, 1).to(device)
            fake_labels = torch.zeros(b, 1).to(device)

            loss_d = bce(discriminator(real_hr), real_labels) + \
                     bce(discriminator(fake_hr.detach()), fake_labels)
            opt_d.zero_grad(); loss_d.backward(); opt_d.step()

            # ── Train Generator ──────────────────────────────
            loss_g, img_l, adv_l, per_l = criterion_g(
                discriminator(fake_hr), fake_hr, real_hr)
            opt_g.zero_grad(); loss_g.backward(); opt_g.step()

            running_d += loss_d.item()
            running_g += loss_g.item()
            loop.set_postfix(D=loss_d.item(), G=loss_g.item(),
                             Img=img_l.item(), Adv=adv_l.item(), Per=per_l.item())

        epoch_g_loss = running_g / len(dataloader)

        # Save sample images every epoch
        generator.eval()
        with torch.no_grad():
            sample_fake = generator(real_lr[:1])
            save_image(sample_fake[0], os.path.join(SAMPLES_DIR, f"epoch_{epoch+1}_fake.png"))
            save_image(real_hr[0],     os.path.join(SAMPLES_DIR, f"epoch_{epoch+1}_real.png"))
            save_image(real_lr[0],     os.path.join(SAMPLES_DIR, f"epoch_{epoch+1}_lr.png"))

        # Checkpoint
        if epoch_g_loss < best_loss or (epoch + 1) % 10 == 0:
            best_loss = epoch_g_loss
            torch.save(generator.state_dict(),
                       os.path.join(CHECKPOINT_DIR, f"generator_epoch_{epoch+1}.pth"))
            torch.save(discriminator.state_dict(),
                       os.path.join(CHECKPOINT_DIR, f"discriminator_epoch_{epoch+1}.pth"))
            print(f"  ✓ Checkpoint saved (epoch {epoch+1})")

print("▶ Starting training ...")
train()

# ── CELL 10: Inference (optional) ───────────────────────────

def calculate_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * math.log10(1.0 / math.sqrt(mse.item()))


@torch.no_grad()
def infer(model_path, input_image_path, output_image_path, scale_factor=4, target_image_path=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gen = Generator(scale_factor=scale_factor).to(device)
    if os.path.exists(model_path):
        gen.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        print(f"Loaded weights from {model_path}")
    else:
        print("Warning: model not found, using random weights.")
    gen.eval()

    to_tensor = transforms.ToTensor()
    image     = Image.open(input_image_path).convert('RGB')
    w, h      = image.size
    image     = image.resize(((w // scale_factor) * scale_factor,
                               (h // scale_factor) * scale_factor), Image.Resampling.BICUBIC)
    inp       = to_tensor(image).unsqueeze(0).to(device)
    out       = gen(inp)

    if target_image_path:
        target = to_tensor(Image.open(target_image_path).convert('RGB')).unsqueeze(0).to(device)
        _, _, oh, ow = out.shape
        target = transforms.CenterCrop((oh, ow))(target)
        print(f"PSNR: {calculate_psnr(out, target):.2f} dB")

    result = out.cpu().squeeze(0).clamp(0, 1)
    transforms.ToPILImage()(result).save(output_image_path)
    print(f"Saved enhanced image to {output_image_path}")

# Example inference call (update paths as needed):
# latest_ckpt = os.path.join(CHECKPOINT_DIR, 'generator_epoch_100.pth')
# infer(latest_ckpt, '/path/to/lr_image.tif', '/kaggle/working/enhanced.png')

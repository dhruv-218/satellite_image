import torch
import torch.nn as nn
from torchvision.models import vgg19
import ssl

ssl._create_default_https_context = ssl._create_unverified_context

class GeneratorLoss(nn.Module):
    def __init__(self):
        super(GeneratorLoss, self).__init__()
        
        # 1. Content Loss
        # Often MSE (L2) or L1 loss between generated HR and real HR
        self.content_loss = nn.MSELoss()
        
        # 2. Adversarial Loss
        # Binary Cross Entropy to fool the discriminator
        self.adversarial_loss = nn.BCELoss()
        
        # 3. Perceptual Loss feature extractor (VGG)
        vgg = vgg19(pretrained=True)
        # We extract features from a specific layer, usually relu5_4 or relu2_2
        # Let's say up to the 35th layer (relu5_4)
        self.feature_extractor = nn.Sequential(*list(vgg.features.children())[:36])
        
        # Freeze VGG parameters since it's just used for feature extraction, not training
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
            
    def forward(self, out_labels, out_images, target_images):
        """
        out_labels: Discriminator output probabilities for generated images (wants to be 1)
        out_images: Inferred HR images from Generator
        target_images: True HR images from the dataset
        """
        
        # Adversarial Loss
        # We want the discriminator to predict 1 (Real) for fake images
        target_labels = torch.ones_like(out_labels)
        adversarial_loss = self.adversarial_loss(out_labels, target_labels)
        
        # Process images for VGG (VGG expects ImageNet normalization theoretically, 
        # but often people just pass the scaled [0,1] or [-1, 1] images in SRGAN, 
        # depending on exact formulation. We will assume out_images are [0,1])
        # A simple normalization before VGG (ImageNet stats)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(out_images.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(out_images.device)
        
        out_images_norm = (out_images - mean) / std
        target_images_norm = (target_images - mean) / std
        
        # Perceptual Loss (MSE on VGG features)
        gen_features = self.feature_extractor(out_images_norm)
        real_features = self.feature_extractor(target_images_norm)
        perceptual_loss = self.content_loss(gen_features, real_features)
        
        # Image Space Content Loss
        image_loss = self.content_loss(out_images, target_images)
        
        # Composite Loss weighting (Hyperparameters tuned in SRGAN paper)
        # Adversarial weight is typically 1e-3, perceptual 0.006 or 1 depending on normalization
        total_loss = image_loss + 1e-3 * adversarial_loss + 0.006 * perceptual_loss
        
        return total_loss, image_loss, adversarial_loss, perceptual_loss

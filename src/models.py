import torch
import torch.nn as nn
import math

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.prelu = nn.PReLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = self.conv1(x)
        residual = self.bn1(residual)
        residual = self.prelu(residual)
        residual = self.conv2(residual)
        residual = self.bn2(residual)
        return x + residual

class UpsampleBlock(nn.Module):
    def __init__(self, in_channels, up_scale):
        super(UpsampleBlock, self).__init__()
        # PyTorch's PixelShuffle expects channels * upscale_factor^2
        self.conv = nn.Conv2d(in_channels, in_channels * up_scale ** 2, kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(up_scale)
        self.prelu = nn.PReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.pixel_shuffle(x)
        x = self.prelu(x)
        return x

class Generator(nn.Module):
    def __init__(self, scale_factor=4, num_residual_blocks=16):
        super(Generator, self).__init__()
        
        # Initial feature extraction
        self.conv1 = nn.Conv2d(3, 64, kernel_size=9, padding=4)
        self.prelu = nn.PReLU()
        
        # Residual blocks
        res_blocks = []
        for _ in range(num_residual_blocks):
            res_blocks.append(ResidualBlock(64))
        self.res_blocks = nn.Sequential(*res_blocks)
        
        # Post-residual convolution
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        # Upsampling blocks
        # Upsampling by 4x means two 2x upsampling blocks
        upsample_blocks = []
        num_upsample = int(math.log2(scale_factor))
        for _ in range(num_upsample):
            upsample_blocks.append(UpsampleBlock(64, 2))
        self.upsample_blocks = nn.Sequential(*upsample_blocks)
        
        # Final output layer
        self.conv3 = nn.Conv2d(64, 3, kernel_size=9, padding=4)
        self.tanh = nn.Tanh() # Output in range [-1, 1]

    def forward(self, x):
        out1 = self.prelu(self.conv1(x))
        out = self.res_blocks(out1)
        out2 = self.bn2(self.conv2(out))
        out = out1 + out2 # Skip connection
        out = self.upsample_blocks(out)
        out = self.conv3(out)
        out = self.tanh(out)
        # Assuming input is standardized; outputting tanh means we should 
        # denormalize from [-1, 1] to [0, 1] downstream if needed.
        return (out + 1.0) / 2.0


class DiscriminatorBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(DiscriminatorBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.leaky_relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.leaky_relu(self.bn(self.conv(x)))

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        
        # Input size expected: (B, 3, H, W) where H, W are HR image dimensions
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            DiscriminatorBlock(64, 64, stride=2),
            DiscriminatorBlock(64, 128, stride=1),
            DiscriminatorBlock(128, 128, stride=2),
            DiscriminatorBlock(128, 256, stride=1),
            DiscriminatorBlock(256, 256, stride=2),
            DiscriminatorBlock(256, 512, stride=1),
            DiscriminatorBlock(512, 512, stride=2),
        )
        
        # The adaptive average pool ensures the final classifier can handle variable 
        # sized inputs and always gives a fixed length output feature map before dense layers
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.classifier = nn.Sequential(
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 1),
            nn.Sigmoid() # Output probability of being real
        )

    def forward(self, x):
        out = self.net(x)
        out = self.adaptive_pool(out)
        # Flatten
        out = out.view(out.size(0), -1)
        out = self.classifier(out)
        return out


if __name__ == '__main__':
    # Quick sanity test
    dummy_lr = torch.randn(1, 3, 64, 64) # Batch, Channels, Height, Width
    g = Generator(scale_factor=4)
    out_hr = g(dummy_lr)
    print(f"Generator input shape: {dummy_lr.shape}")
    print(f"Generator output shape: {out_hr.shape}") # Should be (1, 3, 256, 256)
    
    d = Discriminator()
    prob = d(out_hr)
    print(f"Discriminator output shape: {prob.shape}") # Should be (1, 1)

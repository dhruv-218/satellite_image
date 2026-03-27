import os
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class SatelliteDataset(Dataset):
    def __init__(self, root_dir, lr_transform=None, hr_transform=None):
        """
        Args:
            root_dir (string): Directory with all the images.
                Expected structure:
                root_dir/
                    hr/ (High resolution patches)
                    lr/ (Low resolution paired patches)
            lr_transform: Transformations to apply to LR images.
            hr_transform: Transformations to apply to HR images.
        """
        self.root_dir = root_dir
        self.hr_dir = os.path.join(root_dir, 'hr')
        self.lr_dir = os.path.join(root_dir, 'lr')
        
        # We assume the filenames are exactly identical between HR and LR
        self.image_filenames = [f for f in os.listdir(self.hr_dir) if f.endswith('.tif')]
        
        # Default transforms if none provided
        if lr_transform is None:
            self.lr_transform = transforms.Compose([
                transforms.ToTensor(), # Converts to [0, 1]
            ])
        else:
            self.lr_transform = lr_transform
            
        if hr_transform is None:
            self.hr_transform = transforms.Compose([
                transforms.ToTensor(), # Converts to [0, 1]
                # Some papers use [-1, 1] normalization, e.g. transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                # For simplicity, we stick to [0, 1] unless explicitly needed by the model design.
                # Our Generator has a tanh output, scaling [-1, 1] -> [0, 1] so target should be [0, 1]
            ])
        else:
            self.hr_transform = hr_transform

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        img_name = self.image_filenames[idx]
        
        hr_path = os.path.join(self.hr_dir, img_name)
        lr_path = os.path.join(self.lr_dir, img_name)
        
        # Convert to RGB (satellite data sometimes has an Alpha channel)
        hr_image = Image.open(hr_path).convert('RGB')
        lr_image = Image.open(lr_path).convert('RGB')
        
        if self.hr_transform:
            hr_image = self.hr_transform(hr_image)
            
        if self.lr_transform:
            lr_image = self.lr_transform(lr_image)
            
        return {'lr': lr_image, 'hr': hr_image}


# Testing the dataset
if __name__ == '__main__':
    from torch.utils.data import DataLoader
    
    # Path relative or absolute
    dataset_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    
    # Simple check if directories exist and have files
    if os.path.exists(os.path.join(dataset_path, 'hr')) and len(os.listdir(os.path.join(dataset_path, 'hr'))) > 0:
        sat_dataset = SatelliteDataset(root_dir=dataset_path)
        
        print(f"Dataset length: {len(sat_dataset)}")
        
        dataloader = DataLoader(sat_dataset, batch_size=4, shuffle=True, num_workers=0)
        
        for i, batch in enumerate(dataloader):
            print(f"Batch {i}")
            print(f"LR batch shape: {batch['lr'].shape}")
            print(f"HR batch shape: {batch['hr'].shape}")
            break
            
    else:
        print("Data directory not found or empty. Skipping test.")

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_dataloader(batch_size=128):
    transform = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.MNIST(root="../data", train=True, download=False, transform=transform)
    test_ds = datasets.MNIST(root="../data", train=False, download=False, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader
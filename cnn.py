import torch
import torch.nn as nn
from torch.nn import functional as F
from dataload import get_dataloader
import matplotlib.pyplot as plt
import os
import wandb
from tqdm import tqdm

class CNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x

    def train_epoch(self, model, train_loader, optimizer, device):
        model.train()
        total_loss = 0
        total_correct = 0
        total_samples = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total_samples += x.size(0)
        return total_loss / len(train_loader), total_correct / total_samples
    
    @torch.no_grad()
    def eval_epoch(self, model, test_loader, device):
        model.eval()
        total_loss = 0
        total_correct = 0
        total_samples = 0
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            total_loss += loss.item()
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total_samples += x.size(0)
        return total_loss / len(test_loader), total_correct / total_samples


def show_results(train_accuracy_list, test_accuracy_list, train_loss_list, test_loss_list , epoch, figure_dir):
    fig, axes = plt.subplots(1, 3, figsize=(10, 10), dpi=300)
    axes[0].plot(train_accuracy_list)
    axes[0].set_title("Train Accuracy")
    axes[1].plot(test_accuracy_list)
    axes[1].set_title("Test Accuracy")
    axes[2].plot(train_loss_list, label="Train Loss")
    axes[2].plot(test_loss_list, label="Test Loss")
    axes[2].legend()
    plt.savefig(f"{figure_dir}/results_{epoch}.png", dpi=300)
    plt.close(fig)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN(num_classes=10).to(device)
    train_loader, test_loader = get_dataloader()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    figure_dir = "fig"
    os.makedirs(figure_dir, exist_ok=True)
    train_accuracy_list = []
    test_accuracy_list = []
    train_loss_list = []
    test_loss_list = []
    for epoch in range(20):
        train_loss, train_accuracy = model.train_epoch(model, train_loader, optimizer, device)
        test_loss, test_accuracy = model.eval_epoch(model, test_loader, device)
        train_accuracy_list.append(train_accuracy)
        test_accuracy_list.append(test_accuracy)
        train_loss_list.append(train_loss)
        test_loss_list.append(test_loss)
        print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} | Train Accuracy: {train_accuracy:.4f} | Test Loss: {test_loss:.4f} | Test Accuracy: {test_accuracy:.4f}")
        
    save_weights(model, "weights.pth")
    show_results(train_accuracy_list, test_accuracy_list, train_loss_list, test_loss_list, 20, figure_dir)

if __name__ == "__main__":
    main()
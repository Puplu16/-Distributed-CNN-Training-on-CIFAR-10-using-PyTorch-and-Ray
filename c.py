import ray
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import os

# Initialize Ray
ray.init(ignore_reinit_error=True)

# Define CNN Model
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(64 * 32 * 32, 128)  # Adjusted input size to match output from conv layers
        self.fc2 = nn.Linear(128, 10)  # 10 output classes for CIFAR-10

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.flatten(x, 1)  # Flatten all dimensions except the batch size
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

# Training function for each worker
def train(rank, world_size):
    # Set environment variables for distributed training
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"

    # Initialize distributed process group
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    
    # Set device for each process (use CUDA if available, else CPU)
    device = torch.device(f'cuda:{rank}' if torch.cuda.is_available() else 'cpu')
    
    # Model setup and move it to the respective device
    model = CNN().to(device)
    
    # Use DistributedDataParallel only if GPU is available
    model = DDP(model, device_ids=[rank] if torch.cuda.is_available() else None)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # CIFAR-10 Dataset and DataLoader
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Normalize for CIFAR-10
    ])
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    
    # Distributed Sampler to divide dataset among workers
    train_sampler = torch.utils.data.distributed.DistributedSampler(trainset, num_replicas=world_size, rank=rank)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, sampler=train_sampler)

    # Training loop
    for epoch in range(5):  # Train for 5 epochs
        running_loss = 0.0
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"Rank {rank}, Epoch {epoch+1}, Loss: {running_loss / len(trainloader)}")

    # Save model weights (only on the master worker)
    if rank == 0:
        torch.save(model.state_dict(), "cnn_model.pth")
        print("Model saved!")

# Remote Trainer using Ray
@ray.remote
def train_remote(rank, world_size):
    train(rank, world_size)

# Number of workers for distributed training
world_size = 2  # Set this to the number of GPUs or machines you are using

# Launching distributed training using Ray
futures = [train_remote.remote(i, world_size) for i in range(world_size)]
ray.get(futures)  # Wait for all workers to finish

print("Distributed training complete.")

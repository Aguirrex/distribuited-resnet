import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

# macos
import torch.backends.mps as mps

import numpy as np
import random
import psutil
from statistics import multimode

# seed 42
torch.manual_seed(42)

mean = (0.4914, 0.4822, 0.4465)
std  = (0.2470, 0.2435, 0.2616)



transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

train_cifar_10 = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
test_cifar_10 = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

train, val = torch.utils.data.random_split(train_cifar_10, [45000, 5000])

# loaders
# TODO try different batch_size and different num_workers

train_loader = torch.utils.data.DataLoader(train, batch_size=128, shuffle=True, num_workers=2)
val_loader = torch.utils.data.DataLoader(val, batch_size=128, shuffle=False, num_workers=2)
test_loader = torch.utils.data.DataLoader(test_cifar_10, batch_size=128, shuffle=False, num_workers=2)

# device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
device = "cpu"

# --- lightweight profiling state ---
PROC = psutil.Process()
CPU_SAMPLES, MEM_SAMPLES = [], []
_PRIMED_PIDS = set()

def _sample_resources():
    # CPU % (sum main + children)
    total_cpu = PROC.cpu_percent(None)
    for c in PROC.children(recursive=True):
        try:
            if c.pid not in _PRIMED_PIDS:
                c.cpu_percent(None)  # prime first measurement
                _PRIMED_PIDS.add(c.pid)
            total_cpu += c.cpu_percent(None)
        except Exception:
            pass
    CPU_SAMPLES.append(int(round(total_cpu)))
    # RSS in MB (main process)
    MEM_SAMPLES.append(int(round(PROC.memory_info().rss / (1024 * 1024))))

class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1, downsample: nn.Module | None = None):
        super(BasicBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_planes, planes, stride=stride, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.downsample = downsample

    def forward(self, x):
        identity = x

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)

        if self.downsample is not None:
            identity = self.downsample(identity)

        x += identity
        x = self.relu(x)
        return x
    
class Resnet(nn.Module):
    def __init__(self, block, layers, num_classes=10):
        super(Resnet, self).__init__()
        self.in_planes = 16

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(block, 16, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 32, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 64, layers[2], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_planes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes)
            )
        
        layers = []

        layers.append(
            block(
                in_planes=self.in_planes,
                planes=planes,
                stride=stride,
                downsample=downsample
            )
        )

        self.in_planes = planes

        for _ in range(1, blocks):
            layers.append(
                block(
                    in_planes=self.in_planes,
                    planes=planes,
                    stride=1,
                    downsample=None
                )
            )

        return nn.Sequential(*layers)
    
    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x
    
def train_step(model, dataloader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0

    for images, labels in dataloader:

        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
    
        optimizer.step()
        _sample_resources()  # profile after each batch

        running_loss += loss.item() * images.size(0)

    epoch_loss = running_loss / len(dataloader.dataset)

    return epoch_loss

def val_step(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in dataloader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            _, predicted = torch.max(outputs.data, 1)

            total_samples += labels.size(0)
            
            correct_predictions += (predicted == labels).sum().item()
            running_loss += loss.item() * images.size(0)
            _sample_resources()  # profile during eval too

    epoch_loss = running_loss / len(dataloader.dataset)
    accuracy = (correct_predictions / total_samples) * 100
    
    return epoch_loss, accuracy

# --- wrap training/evaluation to avoid multiprocessing import issue on macOS ---
def main():
    model = Resnet(BasicBlock, [5, 5, 5])
    model.to(device)

    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)

    import time
    start_time = time.time()
    EPOCHS = 15

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # prime CPU% sampling
    PROC.cpu_percent(None)

    best_val_accuracy = 0.0

    for epoch in range(EPOCHS):
        train_loss = train_step(model, train_loader, optimizer, loss_function, device)
        print("Train loss: ", train_loss)

        # val_loss, val_accuracy = val_step(model, val_loader, loss_function, device)
        # print("Validation loss: ", val_loss)
        # print("Accuracy: ", val_accuracy)

        # if val_accuracy > best_val_accuracy:
        #     best_val_accuracy = val_accuracy
        #     torch.save(model.state_dict(), 'resnet32_cifar10_best.pth')
        #     print(f"Nuevo mejor modelo guardado con {best_val_accuracy:.2f}% de precisión.")

        scheduler.step()

    print("Total training time: {:.2f} seconds".format(time.time() - start_time))

    test_loss, test_accuracy = val_step(
        model=model,
        dataloader=test_loader,
        criterion=loss_function,
        device=device
    )
    print(f"Final Results on the Test Set:")
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_accuracy:.2f}%")

    # profiling summary (mode of samples)
    def _mode(v):
        return "N/A" if not v else multimode(v)[0]
    cpu_mode = _mode(CPU_SAMPLES)
    mem_mode = _mode(MEM_SAMPLES)
    print(f"- [ ] CPU (%): {cpu_mode}")
    print(f"- [ ] Memoria (RSS): {mem_mode} MB")

if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    main()
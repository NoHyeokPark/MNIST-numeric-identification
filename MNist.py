#!/usr/bin/env python
# coding: utf-8

# In[3]:


import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms


# In[4]:


torch.cuda.is_available()


# In[5]:


device='cuda'


# In[6]:


nmist_data = datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transforms.ToTensor()
                           )


# In[7]:


eda_loader = torch.utils.data.DataLoader(
    dataset=nmist_data,
    batch_size=128,
    shuffle=True
)


# In[8]:


image, labels = next(iter(eda_loader))


# In[11]:


fig, axes = plt.subplots(4, 8, figsize=(12,6))
for i, ax in enumerate(axes.flat):
    ax.imshow(image[i].squeeze(), cmap='gray_r')
    ax.set_title(f'Label: {labels[i].item()}')
    ax.axis('off')
plt.tight_layout()
plt.show()


# In[14]:


fig, axes = plt.subplots(10, 5, figsize=(10,20))
for digit in range(10):
    idxs=(labels == digit).nonzero().flatten()[:5]
    for i in range(5):
        ax = axes[digit, i]
        ax.imshow(image[idxs[i]].squeeze(), cmap='gray_r')
        ax.axis('off')
        if i == 2:
            ax.set_title(f'number: {digit}', fontsize=12)
plt.tight_layout()
plt.show()


# In[9]:


image.shape


# In[10]:


plt.imshow(image[0].squeeze(), cmap='gray_r')


# In[11]:


image[0]


# In[12]:


model = nn.Sequential(
    nn.Linear(784, 1024),
    nn.BatchNorm1d(1024),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(1024, 512),
    nn.BatchNorm1d(512),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(512, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, 128),
    nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(128, 10)    
)


# In[65]:


model.to(device)


# In[66]:


def init_weights(layer):
    if isinstance(layer, nn.Linear):
        if layer.out_features == 10:
            nn.init.xavier_uniform_(layer.weight)
        else:
            nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
        nn.init.zeros_(layer.bias)     


# In[67]:


model.apply(init_weights)


# In[68]:


criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters())
epochs = 40
Batch = 2048
trLoader = torch.utils.data.DataLoader(dataset=nmist_data, batch_size=Batch, shuffle=True)


# In[69]:


for epoch in range(epochs):
    tl = 0
    for batch_X, batch_y in trLoader:
        optimizer.zero_grad()
        batch_X = batch_X.view(-1, 784)
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        tl += loss.item()
    avgLoss = tl / len(trLoader)
    print(f'Epoch [{epoch+1}/{epochs}], 손실 : {avgLoss:.4f}')


# In[19]:


test_data = datasets.MNIST(
    root='./data',
    train=False,
    download=True,
    transform=transforms.ToTensor()
                           )


# In[20]:


test_loader = torch.utils.data.DataLoader(
    dataset=test_data,
    batch_size=2048,
    shuffle=False
)


# In[72]:


model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images = images.view(-1, 784)
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        _, pred = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (pred == labels).sum().item()
ac = 100 * correct / total
print(f'정확도:{ac:.2f}%')


# In[73]:


visual_loader = torch.utils.data.DataLoader(
    dataset=test_data,
    batch_size=32,
    shuffle=True
)
image32, label32 = next(iter(visual_loader))


# In[ ]:





# In[74]:


image32f = image32.view(-1, 784)
image32f = image32f.to('cuda')


# In[75]:


with torch.no_grad():
    output32 = model(image32f)
    a, pred32 = torch.max(output32, 1)
    pred32 = pred32.cpu()


# In[76]:


print(f'{image32.device} // {label32.device} // {pred32.device}')


# In[25]:


import matplotlib
matplotlib.rcParams['font.family'] = 'Malgun Gothic'  # 맑은 고딕
matplotlib.rcParams['axes.unicode_minus'] = False     # 마이너스(-) 깨짐 방지


# In[78]:


fig, axes = plt.subplots(4, 8, figsize=(14,8))
for i, ax in enumerate(axes.flat):
    ax.imshow(image32[i].squeeze(), cmap='gray_r')
    tlabel = label32[i].item()
    plabel = pred32[i].item()
    ax.set_title(f'참값: {tlabel} | 예측값: {plabel}', fontsize=10, color='blue' if tlabel==plabel else 'red')
    ax.axis('off')
plt.suptitle('pred result for 32 newly loaded test img', fontsize='16')    
plt.tight_layout()
plt.show()


# In[79]:


pred32


# In[22]:


import os
from PIL import Image
import numpy as np
import torch
import matplotlib.pyplot as plt

# 사용자 이미지가 저장된 폴더 경로
img_dir = r'C:/ai_project01/data/myMNIST/'
img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.bmp')])[:32]  # 최대 32장

def convert_to_mnist_tensor(image_path):
    img = Image.open(image_path).convert('L')
    img = img.resize((28, 28))
    img_array = np.array(img)
    img_array = 1.0 - img_array / 255.0  # MNIST와 동일하게 반전 및 정규화
    img_tensor = torch.tensor(img_array, dtype=torch.float32).unsqueeze(0)  # [1,28,28]
    return img_tensor

# 32장 이미지 텐서로 변환
image_list = [convert_to_mnist_tensor(os.path.join(img_dir, fname)) for fname in img_files]
image32 = torch.stack(image_list)  # [32,1,28,28]


# In[81]:


# [32,1,28,28] → [32,784]로 변환
image32f = image32.view(-1, 784).to('cuda')

# 모델 예측
with torch.no_grad():
    output32 = model(image32f)
    _, pred32 = torch.max(output32, 1)
    pred32 = pred32.cpu()


# In[82]:


fig, axes = plt.subplots(4, 8, figsize=(14,8))
for i, ax in enumerate(axes.flat):
    ax.imshow(image32[i].squeeze(), cmap='gray_r')
    plabel = pred32[i].item()
    ax.set_title(f'예측값: {plabel}', fontsize=12, color='blue')
    ax.axis('off')
plt.suptitle('내 그림판 숫자 이미지 예측 결과', fontsize=16)
plt.tight_layout()
plt.show()


# In[56]:


model = nn.Sequential(
    nn.Conv2d(1,64,kernel_size=7, bias=False),
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.Conv2d(64,32,kernel_size=6, bias=False),
    nn.BatchNorm2d(32),
    nn.ReLU(),
    nn.Conv2d(32,16,kernel_size=5, bias=False),
    nn.BatchNorm2d(16),
    nn.ReLU(),    
    nn.Flatten(),
    nn.Linear(16*13*13,1024),
    nn.BatchNorm1d(1024),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(1024, 512),
    nn.BatchNorm1d(512),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(512, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, 128),
    nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(128, 10)    
)
model.to(device)
def init_weights(layer):
    if isinstance(layer, nn.Linear):
        if layer.out_features == 10:
            nn.init.xavier_uniform_(layer.weight)
        else:
            nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
        nn.init.zeros_(layer.bias)  
model.apply(init_weights)        
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters())
epochs = 40
Batch = 2048
trLoader = torch.utils.data.DataLoader(dataset=nmist_data, batch_size=Batch, shuffle=True)


# In[57]:


for epoch in range(epochs):
    tl = 0
    for batch_X, batch_y in trLoader:
        optimizer.zero_grad()
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        tl += loss.item()
    avgLoss = tl / len(trLoader)
    print(f'Epoch [{epoch+1}/{epochs}], 손실 : {avgLoss:.4f}')


# In[58]:


model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        _, pred = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (pred == labels).sum().item()
ac = 100 * correct / total
print(f'정확도:{ac:.2f}%')


# In[59]:


# 사용자 이미지가 저장된 폴더 경로
img_dir = r'C:/ai_project01/data/222/'
img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])[:32]  # 최대 32장

def convert_to_mnist_tensor(image_path):
    img = Image.open(image_path).convert('L')
    img_array = np.array(img)
    img_array = 1.0 - img_array / 255.0  # MNIST와 동일하게 반전 및 정규화
    img_tensor = torch.tensor(img_array, dtype=torch.float32).unsqueeze(0)  # [1,28,28]
    return img_tensor

# 32장 이미지 텐서로 변환
image_list = [convert_to_mnist_tensor(os.path.join(img_dir, fname)) for fname in img_files]
image32 = torch.stack(image_list)  # [32,1,28,28]


# In[60]:


# [32,1,28,28] → [32,784]로 변환
image32f = image32.to('cuda')

# 모델 예측
with torch.no_grad():
    output32 = model(image32f)
    _, pred32 = torch.max(output32, 1)
    pred32 = pred32.cpu()


# In[61]:


fig, axes = plt.subplots(4, 8, figsize=(14,8))
for i, ax in enumerate(axes.flat):
    ax.imshow(image32[i].squeeze(), cmap='gray_r')
    plabel = pred32[i].item()
    ax.set_title(f'예측값: {plabel}', fontsize=12, color='blue')
    ax.axis('off')
plt.suptitle('내 그림판 숫자 이미지 예측 결과', fontsize=16)
plt.tight_layout()
plt.show()


# In[ ]:





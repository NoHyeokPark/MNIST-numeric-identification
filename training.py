#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt


# In[2]:


image = torch.tensor([[[[0.4,0.4,0.4,0.4,0.4,0.4,0.4,0.4,0.4],
                        [0,0,0,0,0,0,0,0,0.4],
                        [0,0,0,0,0,0,0,0,0.4],
                        [0,0,0,0,0,0,0,0,0.4],
                        [0,0,0,0,0,0,0,0,0.4],
                        [0,0,0,0,0,0,0,0,0.4],
                        [0,0,0,0,0,0,0,0,0.4],
                        [0,0,0,0,0,0,0,0,0.4],
                        [0,0,0,0,0,0,0,0,0.4]]]], dtype=torch.float32)


# In[3]:


image.shape


# In[4]:


plt.imshow(image.data.squeeze(), cmap='gray_r', vmin=0, vmax=1)


# In[5]:


label = torch.tensor([[7.]], dtype=torch.float32)


# In[13]:


model = nn.Sequential(
    nn.Conv2d(1,1,kernel_size=3, bias=False),
    nn.ReLU(),
    nn.Flatten(),
    nn.Linear(49,1)
)


# In[14]:


model


# In[15]:


with torch.no_grad():
    model[0].weight.normal_(mean=0.0, std=0.01)
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.0005)
for e in range(1000):
    optimizer.zero_grad()
    relu_result = model[1](model[0](image))
    output = model(image)
    loss = criterion(output, label)
    loss.backward()
    optimizer.step()
    if e%50 == 0 :
        print('='*100)
        print(f'\nEpoch [{e+1}]')
        print(f'필터맵:\n {relu_result.data.squeeze()}')
        print(f'최종 예측값: {output.item():.4f}')
        print(f'손실값: {loss.item():.4f}')
        print(f'수정된 필터값:\n {model[0].weight.data.squeeze()}')
        plt.figure(figsize=(3,3))
        plt.imshow(relu_result.data.squeeze(), cmap='gray_r', vmin=0, vmax=1)
        plt.title(f'Epoch {e+1} - ReLU Result')
        plt.axis('off')
        plt.show()


# In[ ]:





# In[ ]:





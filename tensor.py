#!/usr/bin/env python
# coding: utf-8

# In[6]:


'''
!pip uninstall opencv-python -y
!pip uninstall numpy -y
'''


# In[7]:


'''
!pip install numpy==1.23.5
!pip install opencv-python==4.7.0.72
'''


# In[8]:


import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.callbacks import ModelCheckpoint


# In[9]:


(Xtr,ytr), (Xte,yte) = tf.keras.datasets.mnist.load_data()


# In[10]:


Xtr = Xtr/255.0
Xte = Xte/255.0


# In[12]:


Xtr.shape


# In[13]:


XtrF = Xtr.reshape(-1, 28*28)
XteF = Xte.reshape(-1, 28*28)


# In[138]:


model = tf.keras.Sequential([
    tf.keras.layers.Dense(
        1024,
        input_shape=(784,),
        kernel_initializer='he_uniform'
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.ReLU(),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(
        512,
        kernel_initializer='he_uniform'
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.ReLU(),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(
        256,
        kernel_initializer='he_uniform'
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.ReLU(),
    tf.keras.layers.Dropout(0.2), 
    tf.keras.layers.Dense(
        10,
        kernel_initializer='glorot_uniform',
        activation='softmax'
    )    
])


# In[139]:


model.compile(
    optimizer=tf.keras.optimizers.AdamW(learning_rate=0.08),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.7,
    patience=3,
    verbose=1,
    min_lr=1e-6
)
checkpoint = ModelCheckpoint(
    'best_model.h5',
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)


# In[140]:


model.fit(
    XtrF,
    ytr,
    epochs=50,
    batch_size=2048,
    validation_data=(XteF,yte),
    callbacks=[
        reduce_lr,
        checkpoint
    ]
)


# In[141]:


from tensorflow.keras.models import load_model
model = load_model('best_model.h5')


# In[142]:


loss, accuracy = model.evaluate(
    XteF,
    yte,
    batch_size=2048
)
print(f'accu : {accuracy*100:.2f}%')


# In[143]:


idx = np.random.choice(
    len(XteF),
    32,
    replace=False
)


# In[144]:


Xample = XteF[idx]
yample = yte[idx]


# In[145]:


Xample.shape


# In[146]:


pred = model.predict(Xample)
predLabels = np.argmax(pred, axis=1)


# In[147]:


import matplotlib
matplotlib.rcParams['font.family'] = 'Malgun Gothic'  # 맑은 고딕
matplotlib.rcParams['axes.unicode_minus'] = False     # 마이너스(-) 깨짐 방지


# In[148]:


fig, axes = plt.subplots(4, 8, figsize=(14,8))
for i, ax in enumerate(axes.flat):
    ax.imshow(Xample[i].reshape(28, 28), cmap='gray_r')
    tlabel = yample[i].item()
    plabel = predLabels[i].item()
    ax.set_title(f'참값: {tlabel} | 예측값: {plabel}', fontsize=10, color='blue' if tlabel==plabel else 'red')
    ax.axis('off')
plt.suptitle("32 test img's pred", fontsize='16')    
plt.tight_layout()
plt.show()


# In[149]:


import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# 사용자 이미지가 저장된 폴더 경로
img_dir = r'C:/ai_project01/data/myMNIST/'
img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.bmp')])[:32]  # 최대 32장

def convert_to_mnist_tensor(image_path):
    img = Image.open(image_path).convert('L')
    img = img.resize((28, 28))
    img_array = np.array(img)
    img_array = 1.0 - img_array / 255.0  # MNIST와 동일하게 반전 및 정규화
    return img_array

# 32장 이미지 텐서로 변환
image_list = [convert_to_mnist_tensor(os.path.join(img_dir, fname)) for fname in img_files]


# In[150]:


my = np.array(image_list)


# In[151]:


my = my.reshape(-1, 28*28)


# In[152]:


my.shape


# In[153]:


mypred = model.predict(my)
mypredLabels = np.argmax(mypred, axis=1)


# In[154]:


cor = [0, 1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 0, 2, 3, 4, 5, 6, 7, 8, 9, 3, 4, 5, 3, 7, 4, 5, 6, 7, 8]


# In[155]:


fig, axes = plt.subplots(4, 8, figsize=(14,8))
for i, ax in enumerate(axes.flat):
    ax.imshow(my[i].reshape(28, 28), cmap='gray_r')
    tlabel = cor[i]
    plabel = mypredLabels[i].item()
    ax.set_title(f'참값: {tlabel} | 예측값: {plabel}', fontsize=10, color='blue' if tlabel==plabel else 'red')
    ax.axis('off')
plt.suptitle("32 mytest img's pred", fontsize='16')    
plt.tight_layout()
plt.show()


# In[156]:


import cv2
from tkinter import Tk
from tkinter.filedialog import askopenfilename
from tensorflow.keras.models import load_model


# In[160]:


Tk().withdraw()
file_path = askopenfilename(
    title='이미지 선택',
    filetypes=[('Image Files', '*.png;*.jpg;*.jpeg;*.bmp')]
)
print("선택한 파일:", file_path)


# In[161]:


image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
image = cv2.resize(image, (28, 28))
image = 255 - image
image = image/255.0


# In[162]:


num = np.argmax(model.predict(image.reshape(1, 784)))
plt.imshow(image.squeeze(), cmap='gray_r')
plt.title(f'예측: {num}')
plt.axis('off')
plt.show()


# In[ ]:





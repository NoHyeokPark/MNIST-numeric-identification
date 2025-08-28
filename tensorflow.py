#!/usr/bin/env python
# coding: utf-8

# In[2]:


import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.callbacks import ModelCheckpoint


# In[3]:


(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train.reshape((x_train.shape[0], 28, 28, 1)).astype('float32') / 255.0
x_test = x_test.reshape((x_test.shape[0], 28, 28, 1)).astype('float32') / 255.0


# In[5]:


x_train.shape


# In[70]:


model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        padding='same',
        kernel_initializer='he_uniform'
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.ReLU(),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
    tf.keras.layers.Dropout(0.25),
    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        padding='same',
        kernel_initializer='he_uniform'
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.ReLU(),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
    tf.keras.layers.Dropout(0.25), 
    tf.keras.layers.Conv2D(
        128,
        (3, 3),
        padding='same',
        kernel_initializer='he_uniform'
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.ReLU(),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
    tf.keras.layers.Dropout(0.25),
    tf.keras.layers.Conv2D(
        256,
        (3, 3),
        padding='same',
        kernel_initializer='he_uniform'
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.ReLU(),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
    tf.keras.layers.Dropout(0.25),    
    tf.keras.layers.Flatten(),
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
    tf.keras.layers.Dropout(0.5), 
    tf.keras.layers.Dense(
        10,
        kernel_initializer='glorot_uniform',
        activation='softmax'
    )    
]                           )


# In[66]:


print("GPU 사용 가능한가?", tf.config.list_physical_devices('GPU'))


# In[68]:


conda install cudatoolkit=11.8 cudnn=8.6 -c nvidia


# In[1]:


print("TensorFlow 버전:", tf.__version__)
print("GPU 사용 가능한가?", tf.config.list_physical_devices('GPU'))


# In[71]:


model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


# In[72]:


reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.9,
    patience=3,
    verbose=1,
    min_lr=1e-6
)


# In[73]:


checkpoint = ModelCheckpoint(
    'best_model.h5',
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)


# In[74]:


model.fit(
    x_train,
    y_train,
    epochs=30,
    batch_size=2048,
    validation_data=(x_test, y_test),
    callbacks=[
        reduce_lr,
        checkpoint
    ]
)


# In[76]:


loss, ac = model.evaluate(
    x_test,
    y_test,
    batch_size=2048
)
print(f'정확도 : {ac*100:.2f}%')


# In[77]:


idx = np.random.choice(
    len(x_test),
    32,
    replace=False
)
x_sample = x_test[idx]
y_sample = y_test[idx]
pred = model.predict(x_sample)
pred_labels = np.argmax(pred, axis=1)


# In[75]:


from tensorflow.keras.models import load_model
model = load_model('best_model.h5')


# In[78]:


import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# 사용자 이미지가 저장된 폴더 경로
img_dir = r'C:/ai_project01/data/222/'
img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])[:32]  # 최대 32장

def convert_to_mnist_tensor(image_path):
    img = Image.open(image_path).convert('L')
    img_array = np.array(img).astype(np.float32)

    img_array = (255 - img_array) / 255.0
    img_array = (img_array - img_array.min()) / (img_array.max() - img_array.min())

    if img_array.mean() > 0.5:
        img_array = 1 - img_array
        print('반전')
    else:
        print('그대로')
    return img_array

# 32장 이미지 텐서로 변환
image_list = [convert_to_mnist_tensor(os.path.join(img_dir, fname)) for fname in img_files]


# In[79]:


x_sample = np.expand_dims(np.array(image_list), axis=-1)
pred = model.predict(x_sample)
pred_labels = np.argmax(pred, axis=1)
y_sample = [0,1,0,1,2,3,4,5,6,7,8,9,2,0,1,2,3,4,5,6,7,8,9,3,0,1,2,3,4,5,6,7]


# In[80]:


fig, axes = plt.subplots(4,8, figsize=(14,8))
for i, ax in enumerate(axes.flat):
    ax.imshow(x_sample[i], cmap='gray_r')
    ax.axis('off')
    true = y_sample[i]
    pred = pred_labels[i]
    ax.set_title(
        f'Real: {true} | pred: {pred}',
        fontsize=10,
        color='blue' if true == pred else 'red'
    )
plt.suptitle('32 test', fontsize=16)
plt.tight_layout()
plt.show()


# In[ ]:





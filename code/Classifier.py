import random
import tensorflow
import keras
from tensorflow.keras.layers import LayerNormalization
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.layers import LeakyReLU
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, Flatten, Input
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.optimizers import Adam as opt
from tensorflow.keras.optimizers import SGD as opt
import numpy as np
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator

class FrCNN ():
    def __init__(self,data, labels,savemodel,num_classes):        
        self.data=np.load(data)        
        self.labels=np.load(labels)   
        self.modelpath=savemodel
        self.num_classes =num_classes
    def train(self):
        self.data=self.data
        self.labels=self.labels
        train_X,test_X,train_Y,test_Y = train_test_split(self.data, self.labels, test_size=0.2, random_state=13)
        
        train_X.shape,test_X.shape
        
        classes = np.unique(train_Y)
        nClasses = len(classes)
        
        train_X = train_X.reshape(-1, 224,224, 1)
        test_X = test_X.reshape(-1, 224,224, 1)
        train_X.shape, test_X.shape
        
        train_X = train_X.astype('float32')
        test_X = test_X.astype('float32')
        train_X = train_X / 255.
        test_X = test_X / 255.
        
        train_Y_one_hot = to_categorical(train_Y)
        test_Y_one_hot = to_categorical(test_Y)
        train_X,valid_X,train_label,valid_label = train_test_split(train_X, train_Y_one_hot, test_size=0.2, random_state=13)
        train_X.shape,valid_X.shape,train_label.shape,valid_label.shape
        batch_size = 64        
        num_classes = self.num_classes       
        CNN = Sequential()
        CNN.add(Conv2D(32, kernel_size=(3, 3),activation='linear',input_shape=(224,224,1),padding='same'))
        CNN.add(LeakyReLU(alpha=0.1))
        CNN.add(Dropout(0.25)) #proposed
        CNN.add(MaxPooling2D((2, 2),padding='same'))
        CNN.add(Conv2D(64, (3, 3), activation='linear',padding='same'))
        CNN.add(LeakyReLU(alpha=0.1))
        CNN.add(Dropout(0.25)) #proposed
        CNN.add(MaxPooling2D(pool_size=(2, 2),padding='same'))
        CNN.add(Conv2D(128, (3, 3), activation='linear',padding='same'))
        CNN.add(LeakyReLU(alpha=0.1))                  
        CNN.add(MaxPooling2D(pool_size=(2, 2),padding='same'))
        CNN.add(Flatten())
        CNN.add(Dense(128, activation='linear'))
        CNN.add(LeakyReLU(alpha=0.1))                  
        CNN.add(Dense(num_classes, activation='softmax'))
        learning_rate = 0.1;
        decay_rate = 0.05
        momentum = 0.8
        batch_size=128
        verbose=False        
        epochs = 100
        Chimp_ = opt(lr=learning_rate, momentum=momentum, decay=decay_rate, nesterov=False)  
        CNN.compile(loss=tensorflow.keras.losses.categorical_crossentropy, optimizer=Chimp_,metrics=['accuracy'])
        CNN.fit(train_X, train_label, batch_size=batch_size,epochs=epochs,verbose=0,validation_data=(valid_X, valid_label))
        CNN.save(self.modelpath)        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
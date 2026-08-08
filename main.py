#libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from sklearn.model_selection import train_test_split 
from torch.utils.data import TensorDataset,DataLoader
from utils.models import bookpricemodel
#import data
data=pd.read_csv('book_scrapy/books.csv')
data=data.drop(columns='url')
data.info()
print(data.describe())
x=data.drop(columns='price')
y=data['price']

#data one hot encoder & tf_idf

category=x[['category']]
encoder=OneHotEncoder(sparse_output=False,drop='first')
category_encoded=encoder.fit_transform(category)

title=x['title']
vectorised=TfidfVectorizer()
title_vectorised=vectorised.fit_transform(title)

#combine tf_idf & one hot encoder to create the final x

x=hstack([title_vectorised,category_encoded])
print(x.shape)

#make pd dataframe

x_df=pd.DataFrame(x.toarray())
print(x_df.head())

# split the data

x_train_full,x_test,y_train_full,y_test=train_test_split(x_df,y,test_size=0.2,random_state=42)
x_train,x_valid,y_train,y_valid=train_test_split(x_train_full,y_train_full,test_size=0.2,random_state=42)

#converd pd to numpy after to torch
datasets=[
    x_test,x_train,x_valid,
    y_test,y_train,y_valid
]

datasets=[data.to_numpy() for data in datasets]

datasets=[torch.tensor(data,dtype=torch.float32) for data in datasets]

x_test,x_train,x_valid,y_test,y_train,y_valid= datasets

y_train=y_train.unsqueeze(1)
y_test=y_test.unsqueeze(1)
y_valid=y_valid.unsqueeze(1)

print(y_train.shape)

#tensor dataset

train_dataset=TensorDataset(x_train,y_train)
test_dataset=TensorDataset(x_test,y_test)
valid_dataset=TensorDataset(x_valid,y_valid)

#dataloader

train_dataloader=DataLoader(
    train_dataset,batch_size=32,shuffle=True
)
test_dataloader=DataLoader(
    test_dataset,batch_size=32
)
valid_dataloader=DataLoader(
    valid_dataset,batch_size=32
)

# build model
torch.manual_seed(42)

model=bookpricemodel(x_train.shape[1])
criteion=nn.MSELoss()
optimizer=torch.optim.Adam(
    model.parameters(),lr=0.001,weight_decay=0.00001
)
epochs=30

#training loop

for epoch in range(epochs):
    total_loss=0
    for x_batch,y_batch in train_dataloader:
        optimizer.zero_grad()
        prediction=model(x_batch)
        loss=criteion(prediction,y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    avg_loss=total_loss/len(train_dataloader)    
    print(f'Epoch {epoch+1}/{epochs},loss:{avg_loss:.4f}')

# validation model

model.eval()
total_val_loss=0

with torch.no_grad():
    for x_batch,y_batch in valid_dataloader:
        prediction=model(x_batch)
        loss=criteion(prediction,y_batch)
        total_val_loss +=loss.item()
    
    avg_val_loss=total_val_loss/len(valid_dataloader)
    print(f'validation loss:{avg_val_loss:.4f}')
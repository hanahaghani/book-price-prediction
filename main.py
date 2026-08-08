#libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch

from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from sklearn.model_selection import train_test_split 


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


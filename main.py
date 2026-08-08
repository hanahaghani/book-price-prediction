import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack

data=pd.read_csv('book_scrapy/books.csv')
data=data.drop(columns='url')
data.info()
print(data.describe())
x=data.drop(columns='price')
y=data['price']

category=x[['category']]
encoder=OneHotEncoder(sparse_output=False,drop='first')
category_encoded=encoder.fit_transform(category)

title=x['title']
vectorised=TfidfVectorizer()
title_vectorised=vectorised.fit_transform(title)

x=hstack([title_vectorised,category_encoded])
print(x.shape)

x_df=pd.DataFrame(x.toarray())
print(x_df.head())

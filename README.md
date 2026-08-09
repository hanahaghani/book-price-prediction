# Book Price prediction
ین پروژه بخشی از مسیر یادگیری من در حوزه neural network و web scrapy هست که همزمان با مطالعه کتاب Hands-On Machine Learning و web scraping with python انجام شده.

## web scrapy

با دستور زیر ساختار کلی scrapy را می سازیم
#### $ scrapy startproject book_scrapy
برای ساخت پروژه از سایت https://books.toscrape.com/ به دلیل ساختار ساده و اموزشی استفاده میکنیم. </br>
برای خروجی گرفتن از پروژه در قالب csv از دستور زیر در تردمینال استفاده می کنیم
#### $ scrapy crawl book -O books.csv

## neural network with pyTorch

اولین پروژه End To End با framework pyTorch که به تمرین و یادگیری عملی مباحث شبکه های عصبی پرداختم.</br>


## مراحل انجام کار

-بررسی و پاک سازی داده و جدا سازی x,y </br>
-تبدیل داده متنی به عدد با  one hot encoder , tf_idf  <br/>
-جمع ستون ها با کمک کتابخونه scipy <br/>
-ساخت data frame pandas <br/>
-تقسیم دلده ها به  train ,test , validaition <br/>
-تبدیل داده به numpy و بعد به torch <br/>
-ساهت tensor dataset , data loader <br/>
-ساخت مدل با torch.nn <br/>
-اموزش مدل با tarining loop <br/>
-بصری سازی مدل <br/>
-تست مدل



# Book Price Prediction

This project is part of my learning journey in **Neural Networks and Web Scraping**, developed while studying *Hands-On Machine Learning* and *Web Scraping with Python*.

## Web Scraping

The book data was collected using **Scrapy**.

We first create the Scrapy project structure:

```bash
scrapy startproject book_scrapy
```

For this project, I used Books to Scrape because of its simple and educational structure.

To export the scraped data as a CSV file:
```bash
scrapy crawl book -O books.csv
```
## Neural Network with PyTorch

This is my first end-to-end project using PyTorch, where I applied and practiced the concepts I learned about neural networks.

## Project Steps

Data cleaning and separating features (X) and target (y)

Converting text data into numerical features using One-Hot Encoding and TF-IDF

Combining the feature matrices using SciPy

Creating a Pandas DataFrame

Splitting the data into train, validation, and test sets

Converting the data from NumPy to PyTorch tensors

Creating TensorDataset and DataLoader

Building the neural network using torch.nn

Training the model using a training loop

Visualizing the model architecture and training process

Evaluating the model on the test data

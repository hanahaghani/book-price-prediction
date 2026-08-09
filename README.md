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

### مراحل انجام کار

-بررسی و پاک سازی داده و جدا سازی x,y 
</br>
-تبدیل داده متنی به عدد با  one hot encoder , tf_idf  
<br/>
-جمع ستون ها با کمک کتابخونه scipy 
<br/>
-ساخت data frame pandas 
<br/>
-تقسیم دلده ها به  train ,test , validaition
<br/>
-تبدیل داده به numpy و بعد به torch
<br/>
-ساهت tensor dataset , data loader
<br/>
-ساخت مدل با torch.nn
<br/>
-اموزش مدل با tarining loop
<br/>
-بصری سازی مدل 
<br/>
-تست مدل

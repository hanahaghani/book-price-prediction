import scrapy
from book_scrapy.items import bookitem

class bookSpider(scrapy.Spider):
    name = "book"
    start_urls=[
        'https://books.toscrape.com/'
    ]
    
    def parse(self,response):
        
        for book in response.css("article.product_pod"):
            title=book.css("h3 a::attr(title)").get()
            price=book.css('p.price_color::text').get()
            link=book.css('h3 a::attr(href)').get()
            
            yield response.follow(link,callback=self.parse_book)
            
        next_page=response.css('li.next a::attr(href)').get()
        if next_page: 
            yield response.follow(next_page,callback=self.parse)
            
    def parse_book(self,response):
        title=response.css("h1::text").get()
        price=response.css('p.price_color::text').get()
        category=response.css('ul.breadcrumb li a::text').getall()[-1]
        
        item=bookitem()
        
        item['title']=title
        item['price']=price
        item['category']=category
        item['url']=response.url
        
        yield item
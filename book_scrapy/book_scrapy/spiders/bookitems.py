import scrapy

class bookitem(scrapy.Item):
    title=scrapy.Field()
    price=scrapy.Field()
    category=scrapy.Field()
    url=scrapy.Field()
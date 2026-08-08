# Define here the models for your scraped items
#
# See documentation in:
# https://docs.scrapy.org/en/latest/topics/items.html

from dataclasses import dataclass


@dataclass
class BookScrapyItem:
    # define the fields for your item here like:
    # name: str | None = None
    pass

import scrapy


class bookitem(scrapy.Item):
    title = scrapy.Field()
    price = scrapy.Field()
    category = scrapy.Field()
    url = scrapy.Field()
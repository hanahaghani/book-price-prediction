import requests 
r=requests.get('https://books.toscrape.com',timeout=10)
print(r.status_code)
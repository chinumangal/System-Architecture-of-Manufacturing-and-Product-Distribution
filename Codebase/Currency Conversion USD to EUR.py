import requests
import pandas as pd
from datetime import datetime, timedelta


def get_exchange_rate(date, api_key):
    url = f"https://openexchangerates.org/api/historical/{date}.json?app_id={api_key}&base=USD&symbols=EUR"
    response = requests.get(url)
    data = response.json()
    if 'rates' in data and 'EUR' in data['rates']:
        return data['rates']['EUR']
    else:
        print(f"Rate not found for date: {date}, Response: {data}")
        return None  


start_date = datetime(2011, 1, 1)
end_date = datetime(2023, 12, 31)
delta = timedelta(days=1)
dates = []

while start_date <= end_date:
    dates.append(start_date.strftime('%Y-%m-%d'))
    start_date += delta


api_key = '1f22fb23d1ef4c25bcd8862d662cd903'


exchange_rates = []


for date in dates:
    rate = get_exchange_rate(date, api_key)
    exchange_rates.append({'Date': date, 'USD_to_EUR': rate})


df = pd.DataFrame(exchange_rates)


output_file = 'usd_to_eur_exchange_rates_2011_2023.xlsx'
df.to_excel(output_file, index=False)


print(f"Exchange rates from 2011-01-01 to 2023-12-31 have been saved to {output_file}")

"""Download Sonoma County's public shelter intake/outcome table (Socrata 924a-vesw) to data_sonoma.csv."""
import urllib.request
URL = "https://data.sonomacounty.ca.gov/resource/924a-vesw.csv?$limit=500000"
urllib.request.urlretrieve(URL, "data_sonoma.csv"); print("saved data_sonoma.csv")

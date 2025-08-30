import pandas as pd
from ydata_profiling import ProfileReport

df = pd.read_csv("retail_sales_dataset_custom.csv")

profile = ProfileReport(df, title="data Report", explorative=True)

profile.to_file("data_profile_report.html")
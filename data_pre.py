import pandas as pd
rows = pd.read_excel('./test-reindex-test-v2.xlsx', nrows=30)
rows.to_csv('./test-reindex-test-v2.csv', index=False)
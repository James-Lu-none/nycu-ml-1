import os
print(os.cpu_count())
from joblib import Parallel, delayed, cpu_count
print(cpu_count())
import pandas as pd
import matplotlib.pyplot as plt

from Preisach import *


df = pd.read_csv("/home/danila/python_projects/DataGen/vdp_signal/vdp_signal_disser.csv")

preizah = [Preisach(x) for x in df.values.flatten().tolist()[:37500]]



plt.title("Сигнал")
plt.plot(df.values.flatten().tolist()[:37500], preizah)
plt.show()
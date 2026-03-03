import matplotlib.pyplot as plt
import numpy as np

# module for Preisach converter

# Preisach parameters
L = 1.0
h = 0.01           # шаг расположения гистеронов
count = int(2*L/h) # количество гистеронов в верхней строке или первом столбце
# number of gysterons = count*(count+1)/2

# min value must be equal to 0 (or -1), 
# max value must be equal to 1  
up = 1/(count*(count+1)/2)
down = 0

print("number of hysterons = ", int(count*(count+1)/2))  
R = np.zeros((count, count), dtype=float)

def Preisach_init(R):
    for i in range(count):
        for j in range(count):
            if (i <= j):
                R[i, j] = down
            else: 
                R[i, j] = np.nan


def Preisach(u):
    for i in range(count):
        for j in range(count):
            if (i <= j):  # inverse in comparision to Mathematica code
                if (R[i, j] == down) and (u >= -L+h*j):
                    R[i, j] = up
                if (R[i, j] ==   up) and (u <= -L+h*i):
                    R[i, j] = down
    # summ of all elements above diagonal 
    p = 0
    for i in range(count):
        for j in range(count):
            if (i <= j):
                p += R[i,j]

    return p
 
def print_Preisach(R):
    print("----------------------------")
    for j in range(count-1,-1,-1):
        print("|", end = " ")
        for i in range(count):
            print(R[i,j], end=" ")
        print("|\n")
    print("----------------------------")

def Preisach_visual(R):
    Preisach_data_alpha = []
    Preisach_data_beta = []
    # нарисуем все гистероны черным
    for i in range(count):
        for j in range(count):
            if (j >= i):
                Preisach_data_alpha.append(-L+h*i)
                Preisach_data_beta.append(-L+h*j)

    plt.xlim([-L-3*h, L+3*h])
    plt.ylim([-L-3*h, L+3*h])
    plt.axis("scaled")  # эта команда
#                        не работает на суперкомпьютере    
    plt.plot(Preisach_data_alpha, Preisach_data_beta, \
             "o", markersize = 1.5, color = "gray")
    # r"..." means a raw string
    plt.xlabel(r"$\alpha$")
    plt.ylabel(r"$\beta$")
    plt.grid()
    plt.title("Preisach state")
    plt.savefig("visual_Preisach.pdf")

    Preisach_data_alpha = []
    Preisach_data_beta = []
    # нарисуем включенные гистероны синим
    for i in range(count):
        for j in range(count):
            if (j >= i) and (R[i, j] == up):
                Preisach_data_alpha.append(-L+h*i)
                Preisach_data_beta.append(-L+h*j)

    plt.plot(Preisach_data_alpha, Preisach_data_beta, \
             "o", markersize = 1.5, color = "blue")
    plt.savefig("visual_Preisach.pdf")
    plt.close("all")
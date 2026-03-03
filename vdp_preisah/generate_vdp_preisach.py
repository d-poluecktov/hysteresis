import scipy
from Preisach import *   # module for Preisach converter
import csv

# Van der Pol with Preisach in \dot{x}

# parameters of the dynamical system
# \[Omega] = 1.0; \[Mu] = 5.0; \[Lambda] = 1.0; Amp = 0.2; \[Omega]1 = \2.467;

#2.0 5.0 0.45
#1.5, 5.0, 0.45

#0.55 5.0 0.45

omega, mu, lambd = 0.55, 5.0, 0.45
#Amp >= 1.55, uu = [ -5, 0.1, -4, 0.1] at T=300 destroy of the cycle
Amp_ext = 1.6
omega_ext = 1.05*omega


# initial conditions
x0, y0 = 0.3, 0.3

T = 3600    # evolution time
n = 250   # number of points

def VdP(t, X):
    x, y = X
    xprime = y
    #yprime = -(omega**2)*x + mu*(1-lambd*(x**2))*Preisach(x) + Amp_ext*np.sin(omega_ext*t)
    yprime = (lambd - Preisach(x)**2)*y - omega**2*x + 1.6*np.sin(1.5*t)
    return xprime, yprime

def duffing_oscillator(t, y):
    x, v = y  # y[0] = x (смещение), y[1] = v (скорость)
    dxdt = v
    dvdt = 0.3*np.cos(1.2*t) - 0.3 * v + 1* x - 1*x**3 + Preisach(x)
    return [dxdt, dvdt]

z_prev = 0

def Bouc_Wein(t, z, alpha, beta, A, n, x_dot):
    return -alpha * np.abs(x_dot) * z**n - beta * x_dot * np.abs(z)**n + A * x_dot

def VdP_with_BW(t, X):
    x, y = X
    xprime = y
    # sol = scipy.integrate.solve_ivp(Bouc_Wein, (t, t + 1/250*t), z_prev, args=(1.0, 1.0, 1.0, 2, xprime), t_eval=t_eval)
    yprime = ((lambd - Bouc_Wein(t, z_prev, alpha, beta, 1.0, 2, xprime)**2)*y - omega**2*x + 1.6*np.sin(1.5*t))
    return xprime, yprime

# for omega in [0.35, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
for cnt in range(0, 20):
    alpha = 1 - 0.05*cnt
    beta = 2 - alpha
    t = np.arange(0, T, 1 / 250)
    sol = scipy.integrate.solve_ivp(duffing_oscillator, (0, T), (x0, y0), t_eval=t)

    plt.plot(t, sol.y[0])
    plt.show()

    # segment_length = int(250 * 2)
    # path_to_save = f"/home/danila/python_projects/DataGen/bw_signal/vdp_signal_disser_alpha_{alpha}.csv"
    # with open(path_to_save, mode='w', newline='') as file:
    #     writer = csv.writer(file)
    #     for i in range(0, len(sol.y[0]), segment_length):
    #         segment = sol.y[0][i:i + segment_length]
    #         if len(segment) == segment_length:
    #             writer.writerow(segment)

# t = np.arange(0, T, 1/250)
# sol = scipy.integrate.solve_ivp(VdP, (0, T), (x0, y0), t_eval=t)
#
# # plt.plot(t, sol.y[0])
# # plt.show()
#
#
# segment_length = int(250*2)
# path_to_save = f"/home/danila/python_projects/DataGen/vdp_signal/vdp_signal_disser_omega_0.45.csv"
# with open(path_to_save, mode='w', newline='') as file:
#     writer = csv.writer(file)
#     for i in range(0, len(sol.y[0]), segment_length):
#         segment = sol.y[0][i:i + segment_length]
#         if len(segment) == segment_length:
#             writer.writerow(segment)

import csv
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def van_der_pol_bouc_wen(t, y, lambd, omega, alpha, beta, gamma, n, A):
    x, x_dot, z = y

    x_ddot = (lambd - z**2)*x_dot - omega**2*x + A*np.sin(1.45*t)
    z_dot = alpha * x_dot - beta * np.abs(x_dot) * np.abs(z)**(n-1) * z - gamma * x_dot * np.abs(z)**n

    return [x_dot, x_ddot, z_dot]

omega = 0.55
lambd = 0.45
alpha = 1.0
beta = 0.8
gamma = 0.2
n = 2
A = 1.0

#[x, x_dot, z]
y0 = [0, 0, 0.1]

T = 3600
t_span = (0, T)
t_eval = t = np.arange(0, T, 1/250)

for beta in ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "0.15", "0.25", "0.35", "0.45", "0.55", "0.65", "0.75", "0.85", "0.95", "1.0"]:
    #gamma = 1 - 0.05*cnt

    t = np.arange(0, T, 1 / 250)
    sol = solve_ivp(van_der_pol_bouc_wen, t_span, y0, args=(lambd, omega, alpha, float(beta), gamma, n, A), t_eval=t_eval,
                    method='RK45')

    segment_length = int(250 * 2)
    path_to_save = f"/home/danila/python_projects/DataGen/bw_signal_beta/src/vdp_signal_disser_beta_{beta}.csv"
    with open(path_to_save, mode='w', newline='') as file:
        writer = csv.writer(file)
        for i in range(0, len(sol.y[0]), segment_length):
            segment = sol.y[0][i:i + segment_length]
            if len(segment) == segment_length:
                writer.writerow(segment)


sol = solve_ivp(van_der_pol_bouc_wen, t_span, y0, args=(lambd, omega, alpha, beta, gamma, n, A), t_eval=t_eval, method='RK45')

x = sol.y[0]
x_dot = sol.y[1]
z = sol.y[2]
t = sol.t


plt.plot(t, x, label='Displacement (x)')
plt.xlabel('Time')
plt.ylabel('x')
plt.show()

plt.plot(x, x_dot, label='Velocity (x)', color='orange')
plt.xlabel('x')
plt.ylabel('x_dot')
plt.show()

plt.plot(x, z, label='Hysteresis Variable (z)', color='green')
plt.xlabel('x')
plt.ylabel('z')
plt.show()

# segment_length = int(250*2)
# path_to_save = "/home/danila/python_projects/DataGen/signal_data/vdp_with_bw.csv"
# with open(path_to_save, mode='w', newline='') as file:
#     writer = csv.writer(file)
#     for i in range(0, len(sol.y[0]), segment_length):
#         segment = sol.y[0][i:i + segment_length]
#         if len(segment) == segment_length:
#             writer.writerow(segment)

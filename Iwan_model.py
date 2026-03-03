import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def van_der_pol_iwan(t, y, mu, omega, lambd, F, Omega, kh, fh, N):
    x, v = y[0], y[1]
    zis = y[2:] # internal stat of Iwan model
    Fh = 0.0
    dzi_dt = np.zeros(N)
    for i in range(N):
        zi = zis[i]
        # sticking vs sliding
        if abs(zi) < fh[i] / kh[i]:
            dz = v
        else:
            dz = v * (1 - np.sign(zi) * np.sign(v))
        dzi_dt[i] = dz
        Fh += kh[i] * zi

    # van der Pol + Iwan coupling
    dxdt = v
    dvdt = -mu * (lambd*x**2 - 1) * v - omega**2 * x - Fh + F * np.cos(Omega * t)
    return np.concatenate(([dxdt, dvdt], dzi_dt))

mu = 1.5
omega = 1.0
lambd = 0.2
F = 11.0
Omega = 2.8
N = 100
np.random.seed(42)
kh = np.random.uniform(0.1, 1.0, N)
fh = np.random.uniform(0.1, 0.5, N)

# Initial conditions
y0 = np.zeros(2 + N)
y0[0] = 0.1

t_span = (0, 200)
t_eval = np.linspace(t_span[0], t_span[1], 20000)

sol = solve_ivp(
    van_der_pol_iwan,
    t_span,
    y0,
    args=(mu, omega, lambd, F, Omega, kh, fh, N),
    t_eval=t_eval,
    method='RK45',
    max_step=0.01
)

import numpy as np
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 4))
plt.plot(sol.t, sol.y[0], label='x')
plt.xlabel('Time')
plt.ylabel('Value')
plt.title('Displacment')
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(sol.y[0], sol.y[1], markersize=0.5)
plt.xlabel('Displacement')
plt.ylabel('Velocity')
plt.title('Phase portrait')
plt.tight_layout()
plt.show()

Fh = kh.dot(sol.y[2:, :])

plt.figure(figsize=(6, 4))
plt.plot(sol.y[0], Fh, markersize=0.5)
plt.xlabel('Displacement')
plt.ylabel('Friction Force')
plt.title('Hysteresis Loop')
plt.tight_layout()
plt.show()

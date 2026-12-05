#
# OPTCON-RL 2026/2027
# Plots required by the project
#

import numpy as np
import matplotlib.pyplot as plt

import cost as cst
import armijo
import armijo_merit
import algo_newton_optcon
import algo_sqp_optcon


def plot_trajectory(xx, uu, xx_ref, uu_ref, dt, title, labels=('optimal', 'desired')):
  """
    States and inputs of a trajectory against a reference curve, one subplot per signal

    Example
      fig = plots.plot_trajectory(xx, uu, xx_ref, uu_ref, dyn.dt, 'Optimal trajectory and desired curve')
      fig = plots.plot_trajectory(xx, uu, xx_gen, uu_gen, dyn.dt, 'LQR tracking', labels=('LQR', 'generated'))
  """
  # TODO 12: compute fig: figure of the states and inputs of (xx, uu) against (xx_ref, uu_ref), one subplot per signal
  ### raise NotImplementedError("TODO 12: compute fig: figure of the states and inputs of (xx, uu) against (xx_ref, uu_ref), one subplot per signal")
  
  ### preso ispirazione da main1 coding session 3
  #L# extract how many states and how many inputs we have
  ns, TT = xx.shape  
  ni, _ = uu.shape

  fig, axs = plt.subplots(ns + ni, 1, sharex='all') #L# setup the fig with the right amount of subplots
  axs[0].set_title(title)
  ###num_samples = int(TT / dt)
  ###time_horizon = np.linspace(0, TT, num_samples)
  time_horizon = np.arange(TT) * dt

  for ss in range(ns):
    axs[ss].plot(time_horizon, xx[ss, :], linewidth=2.5, label=f'$x_{ss+1}$', color='tab:blue')
    axs[ss].plot(time_horizon,xx_ref[ss,:], color='gray', linestyle='--', linewidth=1.5, alpha=0.7, label='Reference')
    axs[ss].grid(alpha=0.3, linestyle='-', linewidth=0.5)
    axs[ss].set_ylabel(f'Position $x_{ss+1}$')
    axs[ss].legend(loc='best', framealpha=0.9)

  for ii in range(ni):
    axs[ns+ii].plot(time_horizon, uu[ii, :], linewidth=2.5, label=f'$u_{ii+1}$', color='tab:red')
    axs[ns+ii].plot(time_horizon,uu_ref[ii,:], color='gray', linestyle='--', linewidth=1.5, alpha=0.7, label='Reference')
    axs[ns+ii].grid(alpha=0.3, linestyle='-', linewidth=0.5)
    axs[ns+ii].set_ylabel(f'$u_{ii+1}$')
    axs[ns+ii].set_xlabel('Time [s]')
    axs[ns+ii].legend(loc='best', framealpha=0.9)


  fig.align_ylabels(axs)
  plt.show() ### togliere quando abbiamo finito tutto


  return fig


def plot_iterations(log, xx_ref, uu_ref, dt, title, n_show=4):
  """
    Desired curve, a few intermediate iterates and the last one

    Example
      fig = plots.plot_iterations(log, xx_ref, uu_ref, dyn.dt, 'Intermediate trajectories')
  """
  # TODO 13: compute fig: figure of the desired curve and a few iterates of log['xx_iters'], log['uu_iters'], one subplot per signal
  ###raise NotImplementedError("TODO 13: compute fig: figure of the desired curve and a few iterates of log['xx_iters'], log['uu_iters'], one subplot per signal")

  ### preso ispirazione da main1 coding session 3
  ns, TT = xx_ref.shape  
  ni, _ = uu_ref.shape

  n_iter = log['xx_iters'].shape[0]

  ### questo "giochino" lo abbiamo fatto per assicurare di avere con solo il for tutti i plot ogni n_show e l'ultimo anche se l'ultimo non è multiplo di n_show
  kk_list = list(range(0, n_iter, n_show))
  if kk_list[-1] != n_iter - 1:
    kk_list.append(n_iter - 1)

  for kk in kk_list:
    fig, axs = plt.subplots(ns + ni, 1, sharex='all') #L# setup the fig with the right amount of subplots
    axs[0].set_title(f'{title} - iteration: {kk}')
    ###num_samples = int(TT / dt)
    ###time_horizon = np.linspace(0, TT, num_samples)
    time_horizon = np.arange(TT) * dt
  
    for ss in range(ns):
      axs[ss].plot(time_horizon, log['xx_iters'][kk][ss, :], linewidth=2.5, label=f'$x_{ss+1}$', color='tab:blue')
      axs[ss].plot(time_horizon,xx_ref[ss,:], color='gray', linestyle='--', linewidth=1.5, alpha=0.7, label='Reference')
      axs[ss].grid(alpha=0.3, linestyle='-', linewidth=0.5)
      axs[ss].set_ylabel(f'Position $x_{ss+1}$')
      axs[ss].legend(loc='best', framealpha=0.9)

    for ii in range(ni):
      axs[ns+ii].plot(time_horizon, log['uu_iters'][kk][ii, :], linewidth=2.5, label=f'$u_{ii+1}$', color='tab:red')
      axs[ns+ii].plot(time_horizon,uu_ref[ii,:], color='gray', linestyle='--', linewidth=1.5, alpha=0.7, label='Reference')
      axs[ns+ii].grid(alpha=0.3, linestyle='-', linewidth=0.5)
      axs[ns+ii].set_ylabel(f'$u_{ii+1}$')
      axs[ns+ii].set_xlabel('Time [s]')
      axs[ns+ii].legend(loc='best', framealpha=0.9)

    fig.align_ylabels(axs)
    plt.show() ### togliere quando abbiamo finito tutto


  return fig


def plot_convergence(log, title):
  """
    Norm of the descent direction and cost along the iterations (semi-logarithmic scale),
    plus the constraint violation when available (SQP)

    Example
      fig = plots.plot_convergence(log, "Newton's method")       # log returned by solve
  """
  # TODO 14: compute fig: figure of log['descent_norm'], log['cost'] (and log['constraint_norm'], if present) along the iterations, semilog
  ###raise NotImplementedError("TODO 14: compute fig: figure of log['descent_norm'], log['cost'] (and log['constraint_norm'], if present) along the iterations, semilog")


  n_iter = log['xx_iters'].shape[0]
  interations = np.arange(n_iter)

  if 'constraint_norm' in log and log['constraint_norm'] is not None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
  else:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

  fig.suptitle(title)

  # Descent norm plot
  ax = axes[0]
  ax.plot(interations, log['descent_norm'][:n_iter], color='#1f77b4', lw=2,
          marker='o', markersize=6, markevery=max(1, n_iter//15), label='||d^k||')
  ax.set_xlabel('Iteration k')
  ax.set_ylabel('Descent norm ||d^k||')
  ax.set_yscale('log')
  ax.set_title('Descent Direction (log scale)')
  ax.grid(True, which='both', linestyle='--', alpha=0.6)
  ax.legend(frameon=True)

  # Lagrangian norm plot
  ax = axes[1]
  ax.plot(interations, log['cost'][:n_iter], color='#ff7f0e', lw=2,
          marker='s', markersize=6, markevery=max(1, n_iter//15), label='l^k')
  ax.set_xlabel('Iteration k')
  ax.set_ylabel('Cost')
  ax.set_yscale('log')
  ax.set_title('Cost (log scale)')
  ax.grid(True, which='both', linestyle='--', alpha=0.6)
  ax.legend(frameon=True)

  if 'constraint_norm' in log and log['constraint_norm'] is not None:
    ax = axes[2]
    ax.plot(interations, log['constraint_norm'][:n_iter], color="#22ff0e", lw=2,
            marker='s', markersize=6, markevery=max(1, n_iter//15), label='||h^k||')
    ax.set_xlabel('Iteration k')
    ax.set_ylabel('Contraint norm ||h^k||')
    ax.set_yscale('log')
    ax.set_title('Constraint Norm (log scale)')
    ax.grid(True, which='both', linestyle='--', alpha=0.6)
    ax.legend(frameon=True)

  plt.tight_layout()
  plt.show()

  return fig


def plot_armijo(dyn, log, kk, xx_ref, uu_ref, prm):
  """
    Armijo descent direction plot at iteration kk of Newton's method

    Example
      # Armijo plot of iteration 0; the returned quantities are the ones given to select_stepsize
      fig, cost_fn, JJ, descent_arm = plots.plot_armijo(dyn, log, 0, xx_ref, uu_ref, prm)
  """
  print('Plotting armijo....') #L# aggiunto perchè mi urtava che stava li a frullare senza aver nessun "feedback" a terminale
  QQT = cst.terminal_weight(dyn, xx_ref[:,-1], uu_ref[:,-1], prm.QQt, prm.RRt)
  xx, uu = log['xx_iters'][kk], log['uu_iters'][kk]

  KK, sigma, dx, du, descent_arm, JJ = algo_newton_optcon.descent_direction(dyn, xx, uu, xx_ref, uu_ref, prm, QQT)

  def cost_fn(stepsize):
    xx_temp, uu_temp = algo_newton_optcon.closed_loop_update(dyn, xx, uu, KK, sigma, stepsize)
    return cst.trajectory_cost(xx_temp, uu_temp, xx_ref, uu_ref, prm.QQt, prm.RRt, QQT, getattr(prm, 'input_bounds', None))

  armijo.select_stepsize(cost_fn, JJ, descent_arm, prm.armijo_stepsize0, prm.armijo_c, prm.armijo_beta,
                         prm.armijo_max_iters, plot=True)
  fig = plt.gcf()
  fig.axes[0].set_title(f'Armijo, iteration {kk}')

  return fig, cost_fn, JJ, descent_arm


def plot_armijo_merit(dyn, log, kk, xx_ref, uu_ref, prm):
  """
    Armijo descent direction plot of iteration kk of the SQP method: merit function
    along the direction, its tangent at zero and the Armijo line, with the tested stepsizes

    Return
      - fig, merit_fn, M0, DM0: the figure and the quantities given to armijo_merit.select_stepsize

    Example
      fig, merit_fn, M0, DM0 = plots.plot_armijo_merit(dyn, log, 0, xx_ref, uu_ref, prm)   # log of algo_sqp_optcon.solve
  """
  print('Plotting armijo....') #L# aggiunto perchè mi urtava che stava li a frullare senza aver nessun "feedback" a terminale
  QQT = getattr(prm, 'QQT', None)
  if QQT is None:
    QQT = cst.terminal_weight(dyn, xx_ref[:,-1], uu_ref[:,-1], prm.QQt, prm.RRt)
  xx, uu = log['xx_iters'][kk], log['uu_iters'][kk]

  dx, du, lmbd_qp, ss, M0, DM0, JJ = algo_sqp_optcon.descent_direction(dyn, xx, uu, xx_ref, uu_ref, prm, QQT)
  merit_fn = algo_sqp_optcon.merit_function(dyn, xx, uu, dx, du, xx_ref, uu_ref, prm, QQT, ss)

  armijo_merit.select_stepsize(merit_fn, M0, DM0, prm.armijo_stepsize0, prm.armijo_c, prm.armijo_beta,
                               prm.armijo_max_iters, plot=True)
  fig = plt.gcf()
  fig.axes[0].set_title(f'Armijo on the merit function, iteration {kk}')

  return fig, merit_fn, M0, DM0


def plot_tracking_error(runs, xx_des, dt, title, target='gen'):
  """
    Norm of the tracking error for a list of runs (label, xx, uu), with respect to
    the curve xx_des (ns, TT); target is its name in the label of the axis ('gen', 'ref')

    Example
      runs = [('perturbation x 1.0', xx, uu)]                   # one entry for each initial condition
      fig = plots.plot_tracking_error(runs, xx_gen, dyn.dt, 'LQR: tracking error')
      fig = plots.plot_tracking_error(runs, xx_ref, dyn.dt, 'MPC: tracking error', target='ref')
  """
  # TODO 21: compute fig: figure of the norm of the tracking error xx - xx_des of each run along time, semilog
  ### raise NotImplementedError("TODO 21: compute fig: figure of the norm of the tracking error xx - xx_des of each run along time, semilog")
  
  # Estrazione numero di campioni TT + costruzione dell'asse del tempo (come abbiamo fatto)
  ns, TT = xx_des.shape
  time_horizon = np.arange(TT) * dt

  #creazione figure e assi + titolo
  fig, ax = plt.subplots()
  ax.set_title(title)

  for label, xx, _ in runs:
    tracking_error = np.linalg.norm(xx - xx_des, axis=0)
    ax.plot(time_horizon, tracking_error, lw=2, label=label)

  ax.set_xlabel('Time [s]')
  ax.set_ylabel(f'||x - x_{target}||')
  ax.set_yscale('log')
  ax.grid(True, which='both', linestyle='--', alpha=0.6)
  ax.legend(frameon=True)

  return fig


def plot_inputs(runs, dt, title, u_min=None, u_max=None):
  """
    Inputs of a list of runs (label, xx, uu), one panel for each input, with the box
    constraint u_min <= u <= u_max (dashed lines, region outside the box shaded) if given

    Example
      runs = [('perturbation x 1.0', xx, uu)]                   # e.g., the runs of the MPC
      fig = plots.plot_inputs(runs, dyn.dt, 'MPC: inputs', prm.mpc_u_min, prm.mpc_u_max)
  """
  # TODO 25: compute fig: figure of the inputs of the runs along time, with the box [u_min, u_max] if given
  ###raise NotImplementedError("TODO 25: compute fig: figure of the inputs of the runs along time, with the box [u_min, u_max] if given")  
  label,xx,uu = runs[0]
  ni,TT = uu.shape

  fig, axs = plt.subplots(ni, 1, sharex='all') #L# setup the fig with the right amount of subplots
  fig.suptitle(title)
  time_horizon = np.arange(TT) * dt
  #L# we need to be able to handle both situation in which ni=1 (axs is not an array and there is only one subplot) and ni>1 (axs is an array and there is more subplots)
  axs = np.atleast_1d(axs) ### this function transforms axs into an array of 1 element if it's a scalar, and leaves it as is if it already is an array

  for ii in range(ni):
    axs[ii].plot(time_horizon, uu[ii, :], linewidth=2.5, label=f'$x_{ii+1}$', color='tab:blue')

    #L# !!! u_min and u_max are arrays and not scalars, bc fi ni>1 we have a min and a max for each inpunt not one for all
    
    if u_min is not None and u_max is not None:
      ##mettiamo la riga e un quadrato grigino ### preso inspo da coding session 2 - 1_homework....
      # Shade unfeasible inputs window
      y_min,y_max = axs[ii].get_ylim()
      axs[ii].axhspan(min(y_min,u_min[ii]*1.1), u_min[ii], color='tab:purple', alpha=0.20, zorder=1) ### espediente molto banale per fare il grigino attorno se tutto il grafico è dentro i bounds
      axs[ii].axhspan(u_max[ii], max(y_max,u_max[ii]*1.1), color='tab:purple', alpha=0.20, zorder=1) 
      axs[ii].set_ylim(min(y_min,u_min[ii]*1.1), max(y_max,u_max[ii]*1.1))
      # Draw horizontal  boundary lines for the input bound
      axs[ii].axhline(u_min[ii], color='tab:purple', linestyle='--', linewidth=2, zorder=5)
      axs[ii].axhline(u_max[ii], color='tab:purple', linestyle='--', linewidth=2, zorder=5)

    axs[ii].grid(alpha=0.3, linestyle='-', linewidth=0.5)
    axs[ii].set_ylabel(f'Input $u_{ii+1}$')
    axs[ii].legend(loc='best', framealpha=0.9)
  

  return fig

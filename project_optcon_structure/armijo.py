#
# OPTCON-RL 2026/2027
# Newton's method for optimal control
# Armijo stepsize selection rule on the cost
#

import numpy as np
import matplotlib.pyplot as plt


def select_stepsize(cost_fn, JJ, descent_arm, stepsize0, cc, beta, max_iters, plot=False):
  """
    Stepsize selection via the Armijo rule (backtracking) on the cost

    The cost along the descent direction is a scalar function of the stepsize,

      cost_fn(gamma) = J(u^k + gamma * deltau^k)

    where each evaluation requires a forward simulation of the dynamics.

      accept the stepsize gamma if   cost_fn(gamma) <= JJ + cc * gamma * descent_arm
      otherwise                      gamma = beta * gamma

    Args
      - cost_fn: function of the stepsize only; cost_fn(gamma) is the cost of
        the trajectory obtained with the stepsize gamma
      - JJ: cost at the current iteration, i.e., cost_fn(0)
      - descent_arm: Armijo descent direction at the current iteration, i.e., the
        slope of the tangent of cost_fn at zero,  grad J(u^k)' deltau^k
      - stepsize0: initial stepsize
      - cc, beta: Armijo parameters
      - max_iters: maximum number of backtracking steps
        (if 0, stepsize0 is returned without any test)
      - plot: if True, show the descent plot

    Return
      - stepsize

    Example
      # (xx, uu): current trajectory;  KK, sigma, descent_arm, JJ: from descent_direction
      def cost_fn(stepsize):
        xx_temp, uu_temp = algo_newton_optcon.closed_loop_update(dyn, xx, uu, KK, sigma, stepsize)
        return cost.trajectory_cost(xx_temp, uu_temp, xx_ref, uu_ref, prm.QQt, prm.RRt, QQT)

      stepsize = armijo.select_stepsize(cost_fn, JJ, descent_arm, prm.armijo_stepsize0, prm.armijo_c,
                                        prm.armijo_beta, prm.armijo_max_iters, plot=False)
  """
  stepsize = stepsize0
  stepsizes = []    # tested stepsizes
  costs_armijo = []  # cost at the tested stepsizes

  for ii in range(max_iters):

    JJ_temp = cost_fn(stepsize)

    stepsizes.append(stepsize)
    costs_armijo.append(JJ_temp)

    if JJ_temp > JJ + cc * stepsize * descent_arm or not np.isfinite(JJ_temp):
      # update the stepsize
      stepsize = beta * stepsize
    else:
      break
  else:
    if max_iters > 0:
      print(f'WARNING: no stepsize was found with armijo rule! Using stepsize = {stepsize:.2e}')

  ############################
  # Descent plot
  ############################

  if plot:
    # TODO 15: draw the Armijo plot in a new figure: cost_fn along the direction (steps, values), the line JJ + gamma*descent_arm, the Armijo line with cc, and the tested stepsizes
    #L# raise NotImplementedError("TODO 15: draw the Armijo plot in a new figure: cost_fn along the direction (steps, values), the line JJ + gamma*descent_arm, the Armijo line with cc, and the tested stepsizes")

    #L# preso inspo da coding session 1 - 3b_newton_method_armijo

    steps = np.linspace(0, stepsize0, int(1e3)) ### all the "possible gamma" values armijo evaluates
    values = np.zeros(len(steps))

    ### cost_fn along the direction
    for ii in range(len(steps)):
        step = steps[ii]
        values[ii] = cost_fn(step)
    ### the line JJ + gamma*descent_arm - first order linear apporximation of the cost function
    linear_approx = JJ + steps*descent_arm 
    ### Armijo line with cc
    armijo_line = JJ + cc*descent_arm*steps

    #### plot:

    plt.figure()
    ### cost_fn along the directionn
    plt.plot(steps, values, color='blue', linewidth=2, label='Cost function along the direction', alpha=0.8)
    ### the line JJ + gamma*descent_arm - linear apporximation
    plt.plot(steps, linear_approx, color='red', linewidth=2,label='First order linear approximation (JJ + $\\gamma_{{Armj}}$*direction)', alpha=0.8)
    ### Armijo line with cc
    plt.plot(steps, armijo_line, color='green', linestyle='--', linewidth=2, label=f'Armijo line with c (JJ + c*$\\gamma_{{Armj}}$*direction) with c={cc}', alpha=0.8)

    # Tested and accepted stepsizes
    if len(stepsizes) > 0:
        plt.scatter(stepsizes, costs_armijo, marker='o', s=80, color='orchid',
                        edgecolor='black', linewidth=1, zorder=5,
                        label=f'Tested stepsizes (beta={beta})')
        
        plt.scatter(stepsizes[-1], costs_armijo[-1],
                    marker='*', s=150, color='gold', edgecolor='black', linewidth=2,
                    zorder=6, label=f'Accepted: $\\gamma_{{Armj}}$={stepsizes[-1]:.4f}')

    plt.xlabel('Step Size $\\gamma_{{Armj}}$', fontsize=14)
    plt.ylabel('Cost Value', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()

  return stepsize

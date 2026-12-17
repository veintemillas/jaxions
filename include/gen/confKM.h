#pragma once

/*
 * Future homogeneous initial-condition contract for CONF_KM
 * ==========================================================
 *
 * DESIGN NOTE ONLY: none of the alternatives described below is implemented
 * by this header.  Until this note is implemented, confKM and kini retain the
 * existing four-column ic.dat convention and its massless back-extrapolation.
 *
 * CONF_KM should eventually support two explicit homogeneous-IC conventions.
 *
 * 1. Primordial realignment IC
 * ----------------------------
 * An explicit `realignment` keyword in ic.dat should make the supplied Theta
 * or epsilon the regular primordial value at tau -> 0:
 *
 *     epsilon(tau -> 0) = epsilon_inflation,
 *     epsilon'(tau -> 0) = 0.
 *
 * The code must not integrate from tau=0 itself.  It should obtain the regular
 * solution at the finite simulation time tau_i (using the small-tau expansion
 * or an equivalent regular integration) and then evolve the homogeneous mode
 * and all perturbation modes normally until ct3D.  The primordial velocity is
 * fixed by regularity rather than read as an independent datum.
 *
 * Possible human-readable inputs are, for example,
 *
 *     realignment epsilon 1e-8
 *     realignment theta   pi-1e-8
 *
 * The parser syntax remains to be decided when this path is implemented.
 * Internally the hilltop displacement epsilon, rather than pi-epsilon formed
 * in floating point, must remain authoritative.
 *
 * 2. Phase-space target at tau=1 (backward-compatible default)
 * ------------------------------------------------------------
 * Without the realignment keyword, the existing four entries
 *
 *     Theta_1  ThetaPrime_1  epsilon_1  epsilonPrime_1
 *
 * describe the desired homogeneous phase-space point at tau=1, with
 *
 *     Theta_1       = pi - epsilon_1,
 *     ThetaPrime_1  = -epsilonPrime_1.
 *
 * The epsilon pair is authoritative near the hilltop; the Theta pair is a
 * human-readable redundancy and consistency check.  The initializer should
 * determine (epsilon_i, epsilonPrime_i) at tau_i by solving the discrete
 * two-dimensional shooting problem
 *
 *     F_{tau_i -> 1}(epsilon_i, epsilonPrime_i)
 *       = (epsilon_1, epsilonPrime_1),
 *
 * where F uses the same zero-mode equations, kick/drift splitting, background
 * functions and time-step prescription as the subsequent linear propagator.
 * This makes the requested tau=1 state exact to propagator precision instead
 * of relying on an approximate early-time extrapolation.
 *
 * Massless initial estimate
 * -------------------------
 * Use the massless homogeneous solution to seed (and set the natural scale of)
 * the shooting search.  With the canonical momentum
 *
 *     P_epsilon = R^2 epsilon',
 *
 * the massless solution conserves P_epsilon.  Therefore
 *
 *     P_i = P_1 = R_1^2 epsilonPrime_1,
 *     epsilon_i = epsilon_1
 *                 - P_1 integral_{tau_i}^{1} d tau / R(tau)^2,
 *     epsilonPrime_i = P_1 / R_i^2.
 *
 * In radiation domination, R=tau and R(1)=1, so this reduces to
 *
 *     epsilon_i      = epsilon_1
 *                      + epsilonPrime_1 (1 - 1/tau_i),
 *     epsilonPrime_i = epsilonPrime_1 / tau_i^2.
 *
 * These formulae are an initial guess/bracketing scale only once the massive
 * shooting path exists; they must no longer be accepted as the final ICs.
 *
 * Suggested shooting algorithm
 * ----------------------------
 *  - Obtain the central guess from the massless inverse solution above.
 *  - Propagate the zero mode forward from tau_i to tau=1.
 *  - Form residuals in epsilon and epsilon'.
 *  - Obtain the 2x2 Jacobian from two nearby zero-mode trajectories (or from
 *    the equivalent variational equations) and apply a Newton correction.
 *  - Restrict an unsafe Newton step and geometrically expand the search region
 *    using the massless scales when necessary.
 *  - Iterate to the precision attainable by the actual propagator, then use
 *    the converged state once to initialize the full linear-mode evolution.
 *
 * The auxiliary solve is only two-dimensional, so long-double or
 * multiprecision arithmetic is inexpensive.  Evolving epsilon and preferably
 * P_epsilon avoids both pi-epsilon cancellation and unnecessary Hubble-term
 * cancellation.  A backward integration in log(tau) may provide a useful
 * first guess, but it should not replace the forward consistency check: an
 * arbitrary velocity excites the early massless 1/tau solution and makes the
 * inverse problem sensitive.
 */

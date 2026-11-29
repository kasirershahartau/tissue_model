"""Lateral-inhibition differentiation coupled to the tissue's mechanics.

Neighbouring cells compete: a cell producing more of the differentiation signal
(``delta``) suppresses production in the cells it touches (via ``notch`` and a
repressor). Small initial differences amplify until a salt-and-pepper pattern of
primary cells (high signal) scattered through secondary cells (low signal)
emerges. A cell is called primary once its signal passes a threshold.

Coupling is by CONTACT LENGTH, not neighbour count: a cell that shares a long
border with a neighbour inhibits it more than one touching at a corner.

Contact lengths are normalised by ``length_normalization_factor`` (L0), the
mean cell perimeter of the first frame, so the strength of inhibition does not
change merely because the tissue was built at a different scale.

PHASE 1 vs PHASE 2. L0 normalises TWO things here and nothing else: the contact
coupling below (the ``L0 / perimeter`` factor) and the face stress that feeds
the mechanosensitive gate. It does NOT rescale every length in the equations.
The phase-1 gate divides the face stress by L0 only, which leaves it in
lattice units; ``dimensionless_stress=True`` divides by alpha_SC L0^4 instead,
the SI's dimensionless stress (lengths in units of the mean perimeter).
Measuring all lengths in units of the mean perimeter -- which separates the
length UNIT from the physical lateral-inhibition length

    L0_phys = kappa * beta_D / gamma_R^2,    l0_ratio = L0_phys / <perimeter>

-- was tried on 2026-10-26 and is deferred to phase 2, together with the
literature estimate of ``l0_ratio`` itself (see lateral_inhibition_parameters.md
for the derivation and the sources, which put it at 10^1-10^5 rather than 1).

``l0_ratio`` survives as a plain multiplier on the coupling so phase 2 has its
lever ready. Its default, 1.0, is an exact IEEE no-op, so phase-1 runs are
bit-identical to the archived ones -- which matters, because lateral inhibition
amplifies a 1-ULP difference into a different cell being selected over a long
trajectory.

MECHANOSENSITIVITY. Signal production can additionally be gated by the cell's own
mechanical stress, through a Hill function of the stress computed from
``stress_effectors``. ``mechanosensitivity`` is the gate's half-max: at that
stress the gate is half open, below it production is suppressed, above it
permitted. Setting it to zero disables the coupling and recovers pure lateral
inhibition. This is what lets a mechanical perturbation — an ablation, say —
change where cells differentiate, rather than only how the tissue relaxes.

Note the vocabulary: the stored columns are named for the biological system this
was written for (``atoh_level``, ``delta_level``, cell types ``'HC'``/``'SC'``),
and read as signal / primary / secondary in general use.
"""
import numpy as np
from scipy.integrate import solve_ivp

# The Hill exponent of EVERY Hill function in the model: the repressor's
# inhibition of Delta production (``l``), the signal's activation of the
# repressor and Delta's activation of Atoh1 (``m``) -- the last of which is
# also the l of Eqs. 16-17 that interpolates each cell's mechanics between HC
# and SC -- and, unless overridden, the mechanosensitivity gate. The SI sets it
# to 5 ("a sharp switching response", Supplementary Table 1).
HILL_EXPONENT = 5
# What every PHASE-1 run used. Kept so a run made at it can still be named,
# recognised and reproduced: folder names fold in only an exponent OTHER than
# this one, so the archived l=3 folders keep their names, and run() refuses to
# reuse or resume a folder recorded at a different exponent.
HISTORICAL_HILL_EXPONENT = 3

# The dimensionless rates of Eqs. 7-9, from the literature estimates of SI 2.4:
#   tau_N = gamma_N / gamma_R  (Notch half-life 5.7 h, repressor 0.85 h) = 0.15
#   tau_D = gamma_D / gamma_R  (Dll1 half-life 2.85 h)                   = 0.30
#   beta~ = beta_N / beta_D ~= N_ss tau_N / (D_ss tau_D), with N_ss:D_ss
#           = 1:1                                                        = 0.5
# (beta~ = 0.5 confirmed 2026-11-22; an earlier Supplementary Table 1 printed 2.)
TAU_N = 0.15
TAU_D = 0.30
BETA = 0.5
# Phase 1 ran with all three at 1. As for the Hill exponent, only the SI set is
# folded into folder names, and run() refuses a folder recorded with others.
HISTORICAL_LI_RATES = (1.0, 1.0, 1.0)            # (tau_N, tau_D, beta~)


class LateralInhibitionModel:
    def stress_scale(self):
        """What the mechanosensitive gate divides the face stress
        (sum_e T_e l_e, lattice units) by: L0 in phase 1, alpha_SC L0^4 with
        ``dimensionless_stress`` (see __init__)."""
        L0 = self.length_normalization_factor
        if self.dimensionless_stress:
            return self.alpha_sc * L0 ** 4
        return L0

    def __init__(self, model, l=HILL_EXPONENT, m=HILL_EXPONENT, betaN=1, betaD=1,
                 inhibition=False,
                 notch_repressor_degradation_ratio=TAU_N, length_normalization_factor=1,
                 repressor_sensitivity=1, atoh_sensitivity=1,
                 delta_repressor_degradation_ratio=TAU_D,
                 notch_delta_production_ratio=BETA,
                 stress_effectors=None, mechanosensitivity=0, stress_shift=0.0,
                 stress_hill_exponent=None, l0_ratio=1.0,
                 dimensionless_stress=False, alpha_sc=1.0):
        self.model = model
        # The unit the mechanosensitive gate reads the face stress in. False
        # (phase 1, the default, bit-identical to every archived run): face
        # stress / L0, which still carries the lattice unit -- the face stress
        # sum_e T_e l_e is an ENERGY, so measured with lengths in units of L0
        # and energies in alpha_SC L0^4 it is sum T l / (alpha_SC L0^4), and the
        # phase-1 value is L0^3 alpha_SC times that (a factor ~40, and ~11%
        # larger on the E17.5 arrays than the P0 ones). True: the SI's
        # dimensionless stress, every length in units of the mean initial
        # perimeter L0. Computed on use (stress_scale), so a resume that restores
        # L0 exactly also restores the scale.
        self.dimensionless_stress = bool(dimensionless_stress)
        self.alpha_sc = float(alpha_sc)
        # General parameters
        self.inhibition = inhibition
        self.l = l
        self.m = m

        # Classical model (no contact dependent) parameters
        self.betaN = betaN
        self.betaD = betaD

        # Contact dependent model parameters
        self.notch_repressor_degradation_ratio = notch_repressor_degradation_ratio  # tauN
        self.delta_repressor_degradation_ratio = delta_repressor_degradation_ratio  # tauD
        # L0: mean perimeter of the initial array. It normalises the contact
        # coupling and the face stress, and nothing else (module docstring).
        self.length_normalization_factor = length_normalization_factor
        # Plain multiplier on the coupling, carrying the physical
        # lateral-inhibition length scale in phase 2. 1.0 (an exact no-op) is
        # the historical assumption and what every phase-1 run uses.
        self.l0_ratio = float(l0_ratio)
        self.repressor_sensitivity = repressor_sensitivity  # pR
        self.atoh_sensitivity = atoh_sensitivity  # patoh
        self.notch_delta_production_ratio = notch_delta_production_ratio  # beta~

        self.stress_effectors = stress_effectors
        self.mechanosensitivity = mechanosensitivity  # psigma - the Hill constant
        # Stress SHIFT (K). The mechanosensitivity gate is
        #     increasing_hill(max(face_stress - K, 0), psigma)
        # so production is fully off below K and half-max at K + psigma. K exists
        # because the junction (perimeter-only) stress this gates on is NEGATIVE
        # for support cells, and the old max(stress, 0) clipped every SC to zero,
        # destroying the discrimination. K = 0 reproduces the historical gate
        # exactly. NOTE K is not a redundant offset: the Hill depends on the RATIO
        # psigma/(s-K), so K also sets the gate's STEEPNESS (slope at half-max =
        # m/(4*psigma)). Set K just below the stress you intend to block; putting
        # it far below flattens the gate and washes out the selectivity.
        self.stress_shift = stress_shift
        # Hill exponent for the MECHANOSENSITIVITY gate only. None -> self.m
        # (HILL_EXPONENT), an exact no-op. It is separate from self.m because that exponent is also
        # used by the repressor and signal Hills, so raising it globally would
        # change the whole lateral-inhibition model. A larger value sharpens the
        # stress switch, which is what allows one threshold to separate two
        # populations whose stresses differ only slightly.
        self.stress_hill_exponent = stress_hill_exponent

    # The largest level each channel can reach in the contact-dependent model
    # (Eqs. 7-9): with no signalling, dN/dt = 1 - tau_N N settles at 1/tau_N;
    # Delta's production is a Hill function <= 1, so D <= 1/tau_D; the
    # repressor's production is a Hill function <= 1 against unit
    # degradation, so R <= 1. They bound the random seeding only: no level is
    # capped after an integration step. At the phase-1 rates (all 1) every
    # bound is 1, exactly
    # the values these returned before -- the repressor's used to be written
    # betaN / tau_N, which is 1 only when tau_N is.
    def get_maximal_delta_level(self):
        return self.betaD / self.delta_repressor_degradation_ratio

    def get_maximal_notch_level(self):
        return self.betaN / self.notch_repressor_degradation_ratio

    def get_maximal_repressor_level(self):
        return 1.0

    def get_differentiation_function(self, dt=1.):
        def differentiation(sheet, manager):
            # Notch and delta levels of each cell
            levels = sheet.face_df.loc[:,['notch_level', 'delta_level', 'notch_sensitivity']]
            notch_level = levels.notch_level.to_numpy()
            delta_level = levels.delta_level.to_numpy()
            sensitivity = levels.notch_sensitivity.to_numpy()
            # Mean notch and delta of neighboring cells
            neigh_delta = self.model.get_neighbors_data(self.model.mean_delta).to_numpy()

            def f(x, a):
                return (x**self.l)/(a + x**self.l)

            def g(x):
                return 1/(1 + x**self.m)
            if self.inhibition:
                new_notch = notch_level - dt * notch_level
                new_delta = delta_level + dt * (1 - delta_level)
            else:
                new_notch = notch_level + dt * (self.betaN * f(neigh_delta, sensitivity) - notch_level)
                new_delta = delta_level + dt * (self.betaD * g(notch_level) - delta_level)
            sheet.face_df.loc[:, 'notch_level'] = new_notch
            sheet.face_df.loc[:, 'delta_level'] = new_delta
            self.model.update_cell_type_parameters(new_delta)
            manager.append(differentiation)
        return differentiation

    def get_length_dependent_differentiation_function(self, dt=1., quasi_static=False, atoh_by_repressor=False):

        def differentiation(sheet, manager):
            # Notch and delta levels of each edge.
            # get_contact_matrix() is indexed by unique_id and sized
            # max(unique_id)+1, while every vector below comes from face_df in
            # ROW order. Those agree only while unique_id == row position for
            # every face - true at t=0, false as soon as a face is REMOVED
            # (ablation, delamination), which left the matrix one row/column
            # larger than the state vectors and blew up the matmul. Take the
            # submatrix for the unique_ids actually present, in face_df order,
            # so the two are aligned by construction.
            uids = sheet.face_df["unique_id"].to_numpy(int)
            contact_matrix = self.model.get_contact_matrix()[np.ix_(uids, uids)]
            face_data = sheet.face_df[['repressor_level', 'notch_level', 'delta_level', 'perimeter', 'notch_sensitivity']].copy()
            n_faces = face_data.shape[0]

            initial_y = np.hstack((face_data.notch_level.to_numpy(),
                                   face_data.delta_level.to_numpy(),
                                   face_data.repressor_level.to_numpy()))
            if self.mechanosensitivity > 0:
                face_data["stress"] = self.model.get_face_stress(self.stress_effectors)

            face_sensitivity = face_data.notch_sensitivity.to_numpy()
            face_perimeter = face_data.perimeter.to_numpy()

            # A cell tagged for removal (type == -1, set by BOTH the ablation and
            # the delamination handlers) is collapsing: its prefered_area and
            # prefered_perimeter are driven to 0, so its perimeter tends to 0 and
            # the 1/face_perimeter factors below diverge. That makes the ODE stiff
            # enough that solve_ivp never returns - a HANG, not a crash, which is
            # exactly how it presented. A dying cell is not signalling anyway, so
            # drop it from the coupling and give it a harmless unit perimeter.
            # A no-op whenever nothing is being ablated or delaminated, so it only
            # matters when differentiation is active at the same time as a cell is
            # dying.
            dying = (sheet.face_df["type"].to_numpy() == -1)

            if dying.any():
                contact_matrix = contact_matrix.copy()
                contact_matrix[dying, :] = 0.0
                contact_matrix[:, dying] = 0.0
                face_perimeter = face_perimeter.copy()
                face_perimeter[dying] = 1.0

            def lateral_inhibition_ode(t, y):
                notch_level = y[:n_faces]
                delta_level = y[n_faces:2*n_faces]
                repressor_level = y[2*n_faces:]

                delta_production = self.decreasing_hill(repressor_level, self.repressor_sensitivity)
                if self.mechanosensitivity > 0:
                    face_stress = face_data.stress.to_numpy() / self.stress_scale()
                    delta_production = delta_production * self.increasing_hill(
                            np.maximum(face_stress - self.stress_shift, 0), self.mechanosensitivity,
                            self.stress_hill_exponent)
                # Si - notch in this cell meeting delta in its neighbours, summed
                # over the shared boundaries; Ti is its mirror. PHASE 1 FORM:
                # the only length normalisation is L0/perimeter here (and L0 on
                # the face stress above) -- lengths are NOT globally rescaled.
                # ``l0_ratio`` multiplies the coupling and defaults to 1.0,
                # which is an exact IEEE no-op, so this is bit-identical to the
                # form every archived run was produced with.
                notch_with_neighboring_delta_interaction = (self.l0_ratio * notch_level * (self.length_normalization_factor / face_perimeter) *
                                           np.matmul(contact_matrix, (delta_level / face_perimeter))) # Si - notch in cell with delta in neighbors
                delta_with_neighboring_notch_interaction = (self.l0_ratio * delta_level * (self.length_normalization_factor / face_perimeter) *
                                           np.matmul(contact_matrix, (notch_level / face_perimeter))) # Ti - delta in cell with notch in neighbors
                repressor_production = 0 if self.inhibition else self.increasing_hill(notch_with_neighboring_delta_interaction, face_sensitivity)
                notch_change = 1 - self.notch_repressor_degradation_ratio * notch_level - notch_with_neighboring_delta_interaction
                delta_change = (delta_production - self.delta_repressor_degradation_ratio * delta_level -
                                self.notch_delta_production_ratio * delta_with_neighboring_notch_interaction)
                repressor_change = repressor_production - repressor_level
                return np.hstack((notch_change, delta_change, repressor_change))

            final_y = solve_ivp(lateral_inhibition_ode, (0, dt), initial_y, t_eval=[dt]).y[:,0]
            # No level is CAPPED (decided 2026-11-22). Phase 1 clipped all three
            # to [0, 1], which only ever bit at the phase-1 rates if the
            # integrator overshot; at the SI rates the natural maxima of Notch
            # and Delta are 1/tau_N ~ 6.7 and 1/tau_D ~ 3.3, and any cap
            # rewrites the dynamics. Only the floor at 0 stays: the levels are
            # amounts, and an RK45 undershoot below 0 is integration error, not
            # a state. (So a phase-1 run is reproduced exactly only if it never
            # overshot 1.)
            final_notch_level = np.maximum(final_y[:n_faces], 0)
            final_delta_level = np.maximum(final_y[n_faces:2 * n_faces], 0)
            final_repressor_level = np.maximum(final_y[2 * n_faces:], 0)
            sheet.face_df.loc[:, "notch_level"] = final_notch_level
            sheet.face_df.loc[:, "delta_level"] = final_delta_level
            sheet.face_df.loc[:, "repressor_level"] = final_repressor_level
            if atoh_by_repressor:
                atoh_levels = self.get_atoh_level(final_repressor_level, activation=False)
            else:
                atoh_levels = self.get_atoh_level(final_delta_level, activation=True)
            sheet.face_df.loc[:,"atoh_level"] = atoh_levels
            self.model.update_cell_type_parameters(atoh_levels)
            if not quasi_static:
                manager.append(differentiation)
        return differentiation

    def increasing_hill(self, x, a, m=None):
        m = self.m if m is None else m
        return (x ** m) / (a ** m + x ** m)

    def decreasing_hill(self, x, a):
        return (a**self.l) / ((a**self.l) + (x ** self.l))

    def get_atoh_level(self, level, activation=False):
        if activation:
            return self.increasing_hill(level, self.atoh_sensitivity)
        else:
            return self.decreasing_hill(level, self.atoh_sensitivity)


    def get_aging_sensitivity_function(self, rate, dt=1.):
        def aging_sensitivity(sheet, manager):
            sheet.face_df.loc[:, "notch_sensitivity"] = sheet.face_df.notch_sensitivity.values + rate**dt
            manager.append(aging_sensitivity)
        return aging_sensitivity
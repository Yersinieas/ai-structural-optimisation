import numpy as np

def beam_element_stiffness(E, A, I, L, angle):
    c, s = np.cos(angle), np.sin(angle)
    k = np.array([
        [ E*A/L, 0, 0, -E*A/L, 0, 0],
        [0,  12*E*I/L**3,  6*E*I/L**2, 0, -12*E*I/L**3,  6*E*I/L**2],
        [0,   6*E*I/L**2,  4*E*I/L,    0,  -6*E*I/L**2,  2*E*I/L],
        [-E*A/L, 0, 0, E*A/L, 0, 0],
        [0, -12*E*I/L**3, -6*E*I/L**2, 0,  12*E*I/L**3, -6*E*I/L**2],
        [0,   6*E*I/L**2,  2*E*I/L,    0,  -6*E*I/L**2,  4*E*I/L],
    ])
    T = np.array([
        [c, s, 0, 0, 0, 0],[-s, c, 0, 0, 0, 0],[0,0,1,0,0,0],
        [0,0,0,c,s,0],[0,0,0,-s,c,0],[0,0,0,0,0,1],
    ])
    return T.T @ k @ T


def build_rve_minimal(l, h, theta):
    """Minimal true periodic unit cell: exactly 2 rows (the smallest span
    that repeats, since the staggered tiling alternates offset every row).

    Nodes: row0 = (V_left0, V_right0, P0), row1 = (V_left1, V_right1, P1)
    -- 6 nodes total, no duplication.

    Elements: 2 zigzags per row (normal), 1 normal vertical strut
    (P0 -> V_left1), and 1 "wrap-around" vertical strut (P1 -> periodic
    image of V_right0, shifted by lattice vector (0, 2*a_y)) which is
    handled specially since its far end isn't a real independent DOF --
    it's tied to V_right0's displacement plus the imposed strain shift.
    """
    a_x = 2*l*np.cos(theta)
    a_y = h + l*np.sin(theta)
    ct, st = np.cos(theta), np.sin(theta)

    coords = [
        [0.0, 0.0],              # 0: V_left0
        [a_x, 0.0],              # 1: V_right0
        [l*ct, l*st],            # 2: P0
        [l*ct, a_y],             # 3: V_left1
        [a_x + l*ct, a_y],       # 4: V_right1
        [2*l*ct + l*ct - l*ct, a_y + l*st],  # placeholder, fixed below
    ]
    # P1 sits at row1's offset (l*ct) + l*ct = 2*l*ct = a_x, at height a_y+l*st
    coords[5] = [a_x, a_y + l*st]

    coords = np.array(coords)
    V_left0, V_right0, P0, V_left1, V_right1, P1 = range(6)

    normal_elements = [
        (V_left0, P0), (P0, V_right0),      # row0 zigzag
        (V_left1, P1), (P1, V_right1),      # row1 zigzag
        (P0, V_left1),                       # normal vertical strut
    ]
    # wrap-around: P1 connects to periodic image of V_right0, shifted (0, 2*a_y)
    wraparound = {
        'real_node': P1,
        'master_node': V_right0,
        'phantom_pos': coords[V_right0] + np.array([0.0, 2*a_y]),
        'shift_vec': np.array([0.0, 2*a_y]),  # lattice vector A2 -- used to scale eps_yy
    }

    roles = dict(V_left0=V_left0, V_right0=V_right0, P0=P0,
                 V_left1=V_left1, V_right1=V_right1, P1=P1)

    return coords, normal_elements, wraparound, roles, a_x, a_y


def assemble_periodic_system(coords, normal_elements, wraparound, roles,
                              E, A, I, eps_yy):
    n_nodes = len(coords)
    n_dof = 3*n_nodes
    n_ext = n_dof + 1   # + eps_xx unknown
    EPS_XX = n_dof

    K = np.zeros((n_ext, n_ext))
    f = np.zeros(n_ext)

    def elem_stiffness(n1, n2):
        x1, y1 = coords[n1]; x2, y2 = coords[n2]
        L = np.hypot(x2-x1, y2-y1)
        angle = np.arctan2(y2-y1, x2-x1)
        return beam_element_stiffness(E, A, I, L, angle)

    # normal elements
    for n1, n2 in normal_elements:
        ke = elem_stiffness(n1, n2)
        dofs = [3*n1,3*n1+1,3*n1+2, 3*n2,3*n2+1,3*n2+2]
        for a in range(6):
            for b in range(6):
                K[dofs[a], dofs[b]] += ke[a, b]

    # wrap-around element: real_node <-> phantom(master_node + shift)
    # phantom displacement = u_master + c, where c = (0, shift_y*eps_yy, 0)
    # (shift has zero x-component here, so eps_xx never enters this relation)
    real_n = wraparound['real_node']
    master_n = wraparound['master_node']
    phantom_pos = wraparound['phantom_pos']
    shift_y = wraparound['shift_vec'][1]
    c_vec = np.array([0.0, shift_y*eps_yy, 0.0])

    x1, y1 = coords[real_n]
    x2, y2 = phantom_pos
    L = np.hypot(x2-x1, y2-y1)
    angle = np.arctan2(y2-y1, x2-x1)
    ke = beam_element_stiffness(E, A, I, L, angle)

    dofs = [3*real_n, 3*real_n+1, 3*real_n+2, 3*master_n, 3*master_n+1, 3*master_n+2]
    for a in range(6):
        for b in range(6):
            K[dofs[a], dofs[b]] += ke[a, b]
    load6 = ke @ np.concatenate([np.zeros(3), c_vec])
    for a in range(6):
        f[dofs[a]] -= load6[a]

    return K, f, n_dof, EPS_XX


def compute_effective_poisson_periodic(l, h, theta, t, E_solid, b_depth=1.0, eps_yy=0.001):
    coords, normal_elements, wraparound, roles, a_x, a_y = build_rve_minimal(l, h, theta)
    A = t*b_depth
    I = b_depth*t**3/12

    K, f, n_dof, EPS_XX = assemble_periodic_system(coords, normal_elements, wraparound, roles,
                                                     E_solid, A, I, eps_yy)
    n_ext = n_dof + 1

    C_rows, d_rows = [], []

    def add_pair_constraint(n_right, n_left):
        row = np.zeros(n_ext); row[3*n_right]=1; row[3*n_left]=-1; row[EPS_XX]=-a_x
        C_rows.append(row); d_rows.append(0.0)
        row = np.zeros(n_ext); row[3*n_right+1]=1; row[3*n_left+1]=-1
        C_rows.append(row); d_rows.append(0.0)
        row = np.zeros(n_ext); row[3*n_right+2]=1; row[3*n_left+2]=-1
        C_rows.append(row); d_rows.append(0.0)

    add_pair_constraint(roles['V_right0'], roles['V_left0'])
    add_pair_constraint(roles['V_right1'], roles['V_left1'])

    # pin rigid body translation
    ref = roles['V_left0']
    row = np.zeros(n_ext); row[3*ref] = 1
    C_rows.append(row); d_rows.append(0.0)
    row = np.zeros(n_ext); row[3*ref+1] = 1
    C_rows.append(row); d_rows.append(0.0)

    C = np.array(C_rows); d = np.array(d_rows)
    n_c = C.shape[0]

    M = np.zeros((n_ext+n_c, n_ext+n_c))
    M[:n_ext,:n_ext] = K
    M[:n_ext, n_ext:] = C.T
    M[n_ext:, :n_ext] = C
    rhs = np.zeros(n_ext+n_c)
    rhs[:n_ext] = f
    rhs[n_ext:] = d

    sol = np.linalg.solve(M, rhs)
    eps_xx = sol[EPS_XX]
    return -eps_xx/eps_yy


def masters_evans_nu(l, h, theta):
    return np.cos(theta)**2 / (np.sin(theta)*(h/l + np.sin(theta)))

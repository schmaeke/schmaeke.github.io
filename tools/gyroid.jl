# A sheet-gyroid lattice, the triply periodic minimal surface of additively manufactured heat exchangers and implants,
# compressed between two bonded platens: linear elastic Ti-6Al-4V, meshed with conforming tetrahedra and computed with
# vector P1 elements. It makes a header tile of schmaeke.dev; the picture is rendered from gyroid_surface.vtu (the
# boundary of the computational mesh, so its edges can be shown) in ParaView.
#
#     cd tools && julia --heap-size-hint=20G --project=. gyroid.jl    (a coarse test of the pipeline: … gyroid.jl quick)
#
# Geometry. With k = 2π/a, a = 5 mm the unit cell, the gyroid function is
#     g(x) = sin kx₁ cos kx₂ + sin kx₂ cos kx₃ + sin kx₃ cos kx₁,
# and the sheet gyroid is the solid |g| ≤ t, t = 0.39, a relative density of 0.25 (computed below). The specimen is the
# cube [0, 2a]³ of 2 × 2 × 2 cells (the walls of 3 × 3 × 3 cells would be too thin for P1 at an affordable mesh size,
# and two cells across still show the gyroid's channels clearly at tile size). Its faces lie at the phase where g on a
# face has no critical value within 0.39 of ±t, so the sections cut there are clean bands, never grazing the sheet.
# The cube is invariant under the cyclic exchange of the axes x₁ → x₂ → x₃ → x₁, as g is, so compression along x₁, x₂,
# x₃ must give the same E*. The mesh is cut from a lattice of spacing h = S/m by isosurface stuffing:
# Kuhn tetrahedra, vertices within 0.3 of an edge of the surface snapped onto it (or, where that would join two
# surfaces at a point, pushed away), every tetrahedron cut by the linear interpolant of f = (|g| - t)/k; the cube
# faces are lattice planes.
#
# Problem. Small-strain, geometrically linear elasticity in the solid Ω:
#     -div σ(u) = 0 in Ω,    σ = 2μ ε(u) + λ tr ε(u) I,    E = 110 GPa, ν = 0.34 (Ti-6Al-4V),
#     u = 0 on the face x_d = 0,  u = -δ e_d on the face x_d = S (bonded platens),  σ n = 0 elsewhere,
# loaded along d = 3 (also along 1 and 2 for the symmetry check), δ = 0.1 mm on S = 10 mm, a nominal strain of 1 %.
# Units: mm, N, MPa. E* = (F / S²) / (δ / S) from the platen force F, the sum of the nodal reactions on x_d = S.
#
# Solvers. Lattices up to m = 71 are solved by sparse Cholesky (CHOLMOD), finer ones by conjugate gradients with a
# two-grid preconditioner (Jacobi smoothing, the Cholesky factor of the m = 71 lattice as the coarse grid).
#
# Checks, all written to checks.txt: code checks on solid cubes (a uniaxial patch test, a manufactured solution with
# convergence rates, the bonded cube), the tet meshes (element quality, conformity, connectedness, a closed manifold
# boundary, volume against the relative density of the level set), equilibrium (forces and moments) and Clapeyron's
# theorem on every mesh, convergence of E* in h with Richardson and least-squares extrapolation, E* along the three
# axes, the share of the stress singularity at the rims of the bonded sections, and the published scaling of sheet
# gyroids E*/Es = 0.9 (ρ*/ρs)^1.58 (Ti-6Al-4V, Bioengineering 9, 504, 2022, doi:10.3390/bioengineering9100504).
#
# Output in tools/output/gyroid/: gyroid_surface.vtu (the boundary of the finest mesh) and gyroid.vtu (its volume),
# gyroid_surface_m<m>.vtu for the coarser lattices (larger triangles, to show mesh edges), each with the displacement,
# the von Mises stress (L2 projection onto P1: von_mises; per cell: von_mises_cell) and σ_zz (sigma_zz,
# sigma_zz_cell); and checks.txt. Run time: 5 minutes on 6 threads, peak memory 18 GB (on helios).
using MicroFE, StaticArrays, LinearAlgebra, SparseArrays, Printf, WriteVTK

const out = mkpath(joinpath(@__DIR__, "output", "gyroid"))
const quick = "quick" in ARGS                                   # coarse meshes, to test the pipeline

const ncell, S = 2, 10.0                                        # unit cells per side, specimen side (mm)
const acell = S / ncell                                         # unit cell (mm)
const kg, tg = 2π / acell, 0.39                                     # wave number, sheet half-width in g
const ms = quick ? [24, 34, 48] : [50, 71, 100, 141, 200]      # lattices, h = S/m in steps of √2
const direct = quick ? 34 : 71                                  # lattices up to this one by Cholesky, finer by PCG
const symmetric = quick ? [34, 48] : [71, 141]                  # lattices loaded along all three axes
const α = 0.3                                                   # vertices this close to the surface move onto it
const E, ν = 110e3, 0.34                                        # Ti-6Al-4V (MPa)
const μ, λ = E / 2(1 + ν), E * ν / ((1 + ν) * (1 - 2ν))
const δ = 0.01S                                                 # platen displacement: 1 % nominal strain
const tol = 1e-9 * S                                            # vertices this close to a face lie on it

σ(ε) = 2μ * ε + λ * tr(ε) * I
vonmises(s) = sqrt(3 / 2 * sum(abs2, s - tr(s) / 3 * I))
# loading along axis d: the platens hold the vertices of the boundary faces on x_d = 0 and x_d = S (not vertices that
# merely touch the planes) and move by -δ e_d on x_d = S
bottom(d) = x -> x[d] < tol
top(d) = x -> x[d] > S - tol
platens(d) = Boundary(x -> x[d] < tol || x[d] > S - tol)
squeeze(d) = x -> x[d] > S - tol ? -δ * SVector(ntuple(i -> Float64(i == d), 3)) : zero(SVector{3,Float64})

const t0 = time()
const report = IOBuffer()                                       # everything said goes to checks.txt, too
say(s...) = (println(s...); println(report, s...); flush(stdout))
sprintf(f, args...) = Printf.format(Printf.Format(f), args...)  # @sprintf, for formats split over lines

# ---------------------------------------------------------------------------------------------------------------------
# The solver: elasticity on `mesh` with Dirichlet dofs `fixed` (as for `Field`), their values g(x) and a body force
# f(x), solved by a sparse Cholesky factorization of the free-free block (the matrix is symmetric positive definite
# there). Returns the solution and the matrix; `factor` keeps the number of nonzeros of the matrix and of its factor.
const factor = Ref((0, 0))
function elasticity(mesh, fixed, g; f = nothing)
    X = Field(mesh, P1, 3; dirichlet = fixed)
    A = assemble((u, v, _) -> σ(ε(u)) ⋅ ε(v), X, X)
    b = f === nothing ? zeros(size(A, 1)) : assemble((v, (; x)) -> f(x) ⋅ v, X; degree = 4)
    uh = interpolate!(FEFunction(X), g; dofs = fixeddofs(X))
    solve!(uh, A, b; solver = (K, r) -> (F = cholesky(Symmetric(K)); factor[] = (nnz(K), nnz(F)); F \ r)), A
end

# Force on the body at the vertices selected by `sel`: the sum of the nodal reactions r = A u (no body force) there.
# Dofs are numbered 3(v - 1) + c at vertex v.
reaction(r, mesh, sel) = sum((SA[r[3v-2], r[3v-1], r[3v]] for v in eachindex(mesh.x) if sel(mesh.x[v]));
                             init = zero(SVector{3,Float64}))
modulus(F, d) = -F[d] / S^2 / (δ / S)                           # E* from the force on the face x_d = S

# ---------------------------------------------------------------------------------------------------------------------
# Code checks on solid cubes, with the functions above.
say("== Code checks on solid cubes")

# 1. Patch test: the cube [0, S]³ between frictionless platens (u_z prescribed) with symmetry planes x = 0 and y = 0
# is in uniaxial stress, u = (ν e x, ν e y, -e z) with e = δ / S, which P1 represents exactly: E* = E and the nodal
# values are exact up to round-off.
let mesh = cubemesh(range(0, S, 5), range(0, S, 5), range(0, S, 5))
    uh, A = elasticity(mesh, ["x3-" => 3, "x3+" => 3, "x1-" => 1, "x2-" => 2], squeeze(3))
    e = δ / S
    err = maximum(norm(uh(x) - SA[ν * e * x[1], ν * e * x[2], -e * x[3]]) for x in mesh.x) / δ
    say(sprintf("patch test (uniaxial stress, %d cells): E*/E - 1 = %.2e, max nodal error / δ = %.2e",
                length(mesh.cells), modulus(reaction(A * uh.u, mesh, top(3)), 3) / E - 1, err))
end

# 2. Manufactured solution on the unit cube: u = a φ + B x with φ = sin πx sin πy sin πz, Dirichlet data on the whole
# boundary, body force f = -div σ(u) = 3π² μ φ a - (μ + λ) (∇∇φ) a. P1 converges with rate 2 in L2 and 1 in H1.
const a, B = SA[1.0, -0.5, 0.25] / 100, SA[1.0 2.0 0.0; 0.0 -1.0 0.5; 0.5 0.0 1.0] / 100
φ(x) = prod(sin.(π * x))
∇φ(x) = (s = sin.(π * x); c = cos.(π * x); π * SA[c[1] * s[2] * s[3], s[1] * c[2] * s[3], s[1] * s[2] * c[3]])
function ∇∇φ(x)
    s, c = sin.(π * x), cos.(π * x)
    π^2 * SA[-s[1]*s[2]*s[3] c[1]*c[2]*s[3] c[1]*s[2]*c[3]; c[1]*c[2]*s[3] -s[1]*s[2]*s[3] s[1]*c[2]*c[3];
             c[1]*s[2]*c[3] s[1]*c[2]*c[3] -s[1]*s[2]*s[3]]
end
uexact(x) = a * φ(x) + B * x
let errors = []
    for k in (4, 8, 16, 32)
        mesh = cubemesh(k, k, k)
        uh, _ = elasticity(mesh, Boundary(), uexact; f = x -> 3π^2 * μ * φ(x) * a - (μ + λ) * ∇∇φ(x) * a)
        l2 = sqrt(assemble((w, (; x)) -> sum(abs2, w - uexact(x)), uh; degree = 4))
        h1 = sqrt(assemble((w, (; x)) -> sum(abs2, ∇(w) - a * ∇φ(x)' - B), uh; degree = 4))
        push!(errors, (k, l2, h1))
    end
    norms = (sqrt(assemble(((; x),) -> sum(abs2, uexact(x)), cubemesh(8, 8, 8); degree = 4)),
             sqrt(assemble(((; x),) -> sum(abs2, a * ∇φ(x)' + B), cubemesh(8, 8, 8); degree = 4)))
    for (i, (k, l2, h1)) in enumerate(errors)
        rates = i == 1 ? "" : sprintf(", rates %.2f, %.2f", log2(errors[i-1][2] / l2), log2(errors[i-1][3] / h1))
        say(sprintf("manufactured solution, %2d³ cubes: relative errors L2 %.3e, H1 %.3e", k, l2 / norms[1],
                    h1 / norms[2]), rates)
    end
end

# 3. The solid cube between the bonded platens of the lattice computation: E*/E lies between 1 (frictionless platens)
# and the constrained modulus (1 - ν) / ((1 + ν)(1 - 2ν)) = 1.55 (no lateral strain at all) and converges.
for k in (4, 8, 16, 32)
    mesh = cubemesh(range(0, S, k + 1), range(0, S, k + 1), range(0, S, k + 1))
    uh, A = elasticity(mesh, platens(3), squeeze(3))
    say(sprintf("bonded solid cube, %2d³ cubes: E*/E = %.5f", k, modulus(reaction(A * uh.u, mesh, top(3)), 3) / E))
end

# ---------------------------------------------------------------------------------------------------------------------
# Mesh topology. Components of the graph on 1:n with the given links (union-find): the root of every node.
function roots(n, links)
    parent = collect(1:n)
    root(i) = (while parent[i] != i; parent[i] = parent[parent[i]]; i = parent[i]; end; i)
    for (i, j) in links
        parent[root(i)] = root(j)
    end
    root.(1:n)
end
ncomponents(n, links) = (r = roots(n, links); count(i -> r[i] == i, 1:n))

# Faces of tetrahedra: the pairs of cells sharing a face, the boundary faces (oriented away from their cell), the
# number of faces in more than two cells (0 for a conforming mesh) and the cell of each boundary face.
function faces(x, cells)
    fs = sort!([(Tuple(sort(c[SA[i, j, k]])), e, c[l]) for (e, c) in enumerate(cells)
                for (i, j, k, l) in ((1, 2, 3, 4), (1, 2, 4, 3), (1, 3, 4, 2), (2, 3, 4, 1))])
    links, boundary, bcell, nonconforming, i = Tuple{Int,Int}[], NTuple{3,Int}[], Int[], 0, 1
    while i ≤ length(fs)
        j = i
        while j < length(fs) && fs[j+1][1] == fs[i][1]
            j += 1
        end
        if j == i
            (a, b, c), o = fs[i][1], fs[i][3]
            push!(boundary, ((x[b] - x[a]) × (x[c] - x[a])) ⋅ (x[o] - x[a]) > 0 ? (a, c, b) : (a, b, c))
            push!(bcell, fs[i][2])
        elseif j == i + 1
            push!(links, (fs[i][2], fs[j][2]))
        else
            nonconforming += 1
        end
        i = j + 1
    end
    links, boundary, nonconforming, bcell
end

# A triangulated surface (oriented vertex triples): edges in other than two triangles (0: closed), edges that both
# triangles run through in the same direction (0: consistently oriented), vertices where the surface pinches (more
# than one fan of triangles around them; 0: a manifold), connected pieces (through edges), the Euler characteristic
# χ = V - E + F, so the genus of a closed connected surface is 1 - χ/2, and the vertices of these defects.
function surfacecheck(tris)
    edges = sort!([(minmax(t[i], t[j]), t[i] < t[j], k) for (k, t) in enumerate(tris)
                   for (i, j) in ((1, 2), (2, 3), (3, 1))])
    corner(k, v) = 3(k - 1) + findfirst(==(v), tris[k])            # the corner of triangle k at vertex v
    open, flipped, links, fans, bad, nedges, i = 0, 0, Tuple{Int,Int}[], Tuple{Int,Int}[], Int[], 0, 1
    while i ≤ length(edges)
        j = i
        while j < length(edges) && edges[j+1][1] == edges[i][1]
            j += 1
        end
        nedges += 1
        if j == i + 1
            (v, w), k, l = edges[i][1], edges[i][3], edges[j][3]
            push!(links, (k, l))
            push!(fans, (corner(k, v), corner(l, v)), (corner(k, w), corner(l, w)))
            flipped += edges[i][2] == edges[j][2]
        else
            open += 1
            push!(bad, edges[i][1]...)
        end
        i = j + 1
    end
    fan, first = roots(3length(tris), fans), Dict{Int,Int}()  # a vertex with corners in two fans is pinched
    for (k, t) in enumerate(tris), (q, v) in enumerate(t)
        get!(first, v, fan[3(k-1)+q]) == fan[3(k-1)+q] || push!(bad, v)
    end
    nv = length(first)
    (; open, flipped, pinches = ncomponents(3length(tris), fans) - nv, pieces = ncomponents(length(tris), links),
     χ = nv - nedges + length(tris), bad = unique(bad))
end

# volume (divergence theorem, outward normals), area, and the areas on the cube faces and on z = 0 and z = S
function surfacemeasures(x, tris)
    onface(t, c, k) = all(abs(x[v][k] - c) < tol for v in t)
    area(t) = norm((x[t[2]] - x[t[1]]) × (x[t[3]] - x[t[1]])) / 2
    (V = sum(x[t[1]] ⋅ (x[t[2]] × x[t[3]]) for t in tris) / 6, A = sum(area, tris),
     faces = sum(area(t) for t in tris if any(onface(t, c, k) for c in (0.0, S), k in 1:3); init = 0.0),
     bottom = sum(area(t) for t in tris if onface(t, 0.0, 3); init = 0.0),
     top = sum(area(t) for t in tris if onface(t, S, 3); init = 0.0))
end

# Checks of a tet mesh: element volumes and shape (mean ratio 12 (3V)^⅔ / Σ edge², 1 for the regular tetrahedron,
# → 0 for degenerate ones; and the dihedral angles), conformity and connectedness through faces, and its boundary:
# closed, a manifold, consistently oriented outwards, one piece, enclosing the volume of the cells (else cells would
# overlap).
function meshcheck(mesh)
    x, cells = mesh.x, mesh.cells
    vol = [det([x[c[2]] - x[c[1]] x[c[3]] - x[c[1]] x[c[4]] - x[c[1]]]) / 6 for c in cells]
    quality = [12 * (3abs(V))^(2 / 3) / sum(sum(abs2, x[c[i]] - x[c[j]]) for i in 1:3 for j in i+1:4)
               for (c, V) in zip(cells, vol)]
    # dihedral angle at edge (i, j): between the faces (i, j, k) and (i, j, l), from their normals
    function dihedral(c, i, j, k, l)
        e = x[c[j]] - x[c[i]]
        p, q = (x[c[k]] - x[c[i]]) × e, (x[c[l]] - x[c[i]]) × e
        acosd(clamp(p ⋅ q / (norm(p) * norm(q)), -1, 1))
    end
    pairs6 = ((1, 2, 3, 4), (1, 3, 2, 4), (1, 4, 2, 3), (2, 3, 1, 4), (2, 4, 1, 3), (3, 4, 1, 2))
    angles = extrema(dihedral(c, p...) for c in cells for p in pairs6)
    links, boundary, nonconforming, _ = faces(x, cells)
    (; cells = length(cells), vertices = length(x), V = sum(abs, vol), minq = minimum(quality),
     poor = count(<(0.1), quality), angles, nonconforming, pieces = ncomponents(length(cells), links),
     surface = surfacecheck(boundary), measures = surfacemeasures(x, boundary))
end

# ---------------------------------------------------------------------------------------------------------------------
# The mesh on the lattice of spacing h = S/m. Lattice vertex (i, j, k), 0 ≤ i, j, k ≤ m, is number
# 1 + i + (m+1) j + (m+1)² k; the corners of a lattice cube and its six tetrahedra are numbered as in FoamGen's
# marching tetrahedra (all positively oriented, sharing the diagonal from corner 1 to corner 7). The lattice edges are
# the steps ±o, o ∈ {0,1}³ \ 0.
const corners = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
const kuhn = ((1, 6, 2, 7), (1, 2, 3, 7), (1, 3, 4, 7), (1, 4, 8, 7), (1, 8, 5, 7), (1, 5, 6, 7))
const steps = let o = vec(collect(Iterators.product(0:1, 0:1, 0:1)))[2:end]
    [o; [.-p for p in o]]
end
const prismorder = ((1, 2, 3, 4, 5, 6), (2, 3, 1, 5, 6, 4), (3, 1, 2, 6, 4, 5),  # rotations and the swap of the two
                    (4, 5, 6, 1, 2, 3), (5, 6, 4, 2, 3, 1), (6, 4, 5, 3, 1, 2))  # triangles: vertex k goes first

# Snapping: a lattice vertex whose nearest cut point on its lattice edges lies within α of the edge from it moves
# there and gets f = 0, so it lies on the surface. Vertices on the cube faces move only within them, and vertices
# marked `fixed` (at defects, see `gyroidmesh`) not at all: these get a value of larger magnitude instead, which moves
# the cut points on their edges to α from them. Three passes, as a later push can bring a cut point back near a vertex
# treated before. Returns the vertices moved and those pushed.
function snap!(x, f, m, fixed)
    h, moved, pushed = S / m, falses(length(f)), falses(length(f))
    id(i, j, k) = 1 + i + (m + 1) * (j + (m + 1) * k)
    for pass in 1:3, k in 0:m, j in 0:m, i in 0:m
        v = id(i, j, k)
        (f[v] == 0 || abs(f[v]) > 2h) && continue
        best, tbest, push = 0, α, 0.0
        for o in steps
            ii, jj, kk = i + o[1], j + o[2], k + o[3]
            (0 ≤ ii ≤ m && 0 ≤ jj ≤ m && 0 ≤ kk ≤ m) || continue
            w = id(ii, jj, kk)
            f[v] * f[w] < 0 || continue
            t = f[v] / (f[v] - f[w])
            t < α && (push = max(push, α / (1 - α) * abs(f[w])))  # |f[v]| for the cut point at α
            leaves = any((c == 0 || c == m) && d != 0 for (c, d) in zip((i, j, k), o))
            !leaves && t < tbest && ((best, tbest) = (w, t))
        end
        if best != 0 && !fixed[v]
            x[v] += tbest * (x[best] - x[v])
            f[v] = 0.0
            moved[v] = true
        elseif push > 0
            f[v] = sign(f[v]) * push
            pushed[v] = true
        end
    end
    moved, pushed
end

# Stuffing: per lattice tetrahedron, with its vertices inside (f < 0), on the surface (f = 0) and outside (f > 0), the
# solid part is the convex hull of the inside and surface vertices and of the cut points on the edges from inside to
# outside vertices (one per edge, shared by all tetrahedra around it, appended to x). Returns the cells.
function stuff!(x, f, m)
    id(i, j, k) = Int32(1 + i + (m + 1) * (j + (m + 1) * k))
    cells = SVector{4,Int32}[]
    cuts = Dict{Tuple{Int32,Int32},Int32}()
    cut(a, b) = get!(cuts, (a, b)) do                               # a inside, b outside
        push!(x, x[a] + f[a] / (f[a] - f[b]) * (x[b] - x[a]))
        Int32(length(x))
    end
    tet!(a, b, c, d) = push!(cells, SA[a, b, c, d])
    # pyramid over the quadrilateral q1 q2 q3 q4 (in this order around it) with apex z: split by the diagonal from the
    # smallest vertex number, as the neighbour sharing the quadrilateral does
    pyramid!(q1, q2, q3, q4, z) = min(q1, q3) < min(q2, q4) ? (tet!(q1, q2, q3, z); tet!(q1, q3, q4, z)) :
                                                               (tet!(q2, q3, q4, z); tet!(q2, q4, q1, z))
    # prism with the triangles (p1, p2, p3) and (p4, p5, p6), p1-p4, p2-p5, p3-p6 its lateral edges: with the smallest
    # vertex first, both its lateral quadrilaterals take the diagonal from it, which cuts off the tetrahedron with the
    # opposite triangle, and the rest is a pyramid (Dompierre et al. 1999)
    function prism!(p)
        a, b, c, d, e, g = p[collect(prismorder[argmin(p)])]
        tet!(a, d, e, g)
        pyramid!(b, c, g, e, a)
    end
    I, Z, O = Int32[], Int32[], Int32[]
    inverted = 0
    for k in 0:m-1, j in 0:m-1, i in 0:m-1
        c = ntuple(q -> id(i + corners[q][1], j + corners[q][2], k + corners[q][3]), 8)
        all(f[v] > 0 for v in c) && continue
        for t in kuhn
            v = (c[t[1]], c[t[2]], c[t[3]], c[t[4]])
            empty!(I), empty!(Z), empty!(O)
            for w in v
                push!(f[w] < 0 ? I : f[w] == 0 ? Z : O, w)
            end
            isempty(I) && continue
            inverted += det([x[v[2]] - x[v[1]] x[v[3]] - x[v[1]] x[v[4]] - x[v[1]]]) ≤ 0
            if isempty(O)
                tet!(v...)
            elseif length(I) == 1                                   # one tetrahedron
                tet!(I[1], Z..., (cut(I[1], o) for o in O)...)
            elseif length(I) == 2 && length(O) == 2
                prism!((I[1], cut(I[1], O[1]), cut(I[1], O[2]), I[2], cut(I[2], O[1]), cut(I[2], O[2])))
            elseif length(I) == 2                                   # one outside, one on the surface
                pyramid!(I[1], I[2], cut(I[2], O[1]), cut(I[1], O[1]), Z[1])
            else                                                    # three inside, one outside
                prism!((I[1], I[2], I[3], cut(I[1], O[1]), cut(I[2], O[1]), cut(I[3], O[1])))
            end
        end
    end
    inverted == 0 || error("$inverted lattice tetrahedra inverted by snapping: decrease α")
    cells
end

# The gyroid and its relative density: the volume fraction of |g| ≤ t, by the midpoint rule on n³ points of a cell.
gyroid(x) = (s = sin.(kg * x); c = cos.(kg * x); s[1] * c[2] + s[2] * c[3] + s[3] * c[1])
density(n) = count(x -> abs(gyroid(x)) ≤ tg, (SA[i, j, k] .- 0.5) * acell / n for i in 1:n, j in 1:n, k in 1:n) / n^3

# The mesh on the lattice of spacing h = S/m, from f = (|g| - t)/k (about the distance to the surface, which keeps the
# band in which snap! looks for vertices). Without snapping, the solid in every lattice tetrahedron is convex and
# contains a neighbourhood of its inside vertices, so the boundary is a manifold. A snapped vertex can join two solid
# regions at a point or an edge; the vertices at such defects are not snapped, and the mesh is cut again.
function gyroidmesh(m)
    h = S / m
    fixed = falses((m + 1)^3)
    local x, cells, moved, pushed
    for round in 1:10
        x = vec([SA[i * h, j * h, k * h] for i in 0:m, j in 0:m, k in 0:m])
        f = (abs.(gyroid.(x)) .- tg) ./ kg
        moved, pushed = snap!(x, f, m, fixed)
        cells = stuff!(x, f, m)
        bad = filter(v -> v ≤ length(moved) && moved[v], surfacecheck(faces(x, cells)[2]).bad)
        isempty(bad) && break
        fixed[bad] .= true
    end
    # keep the largest piece (connected through faces)
    r = roots(length(cells), faces(x, cells)[1])
    counts = Dict{Int,Int}()
    foreach(q -> counts[q] = get(counts, q, 0) + 1, r)
    main = argmax(counts)
    volume(c) = abs(det([x[c[2]] - x[c[1]] x[c[3]] - x[c[1]] x[c[4]] - x[c[1]]])) / 6
    Vall = sum(volume, cells)
    keep = cells[r .== main]
    info = (; h, moved = count(moved), pushed = count(pushed), defects = count(fixed), pieces = length(counts),
            removed = 1 - sum(volume, keep) / Vall, ρall = Vall / S^3)
    Mesh(x, keep), info                                         # Mesh drops the vertices of removed pieces
end

# ---------------------------------------------------------------------------------------------------------------------
# Finer meshes. Bisecting every cell of a lattice mesh s times (3 times halves h) keeps its geometry, which separates
# the discretization error from that of the geometry. Such systems are too large for a direct factorization in 28 GB;
# they are solved by conjugate gradients, preconditioned by a symmetric two-grid cycle: damped Jacobi smoothing on the
# fine mesh and an exact (Cholesky) solve on the mesh it was refined from, with P1 interpolation between the two.
function uniform(mesh, s)
    while any(<(s), mesh.gen)
        mesh = first(refine(mesh, findall(<(s), mesh.gen)))
    end
    mesh
end

# P1 interpolation from the mesh c to the vertices of the mesh f, a sparse matrix on 3-component dofs: the weights of a
# vertex are its barycentric coordinates in the cell of c containing it, found through a grid of buckets. For meshes
# that are not nested (two lattices), a vertex just outside c takes the cell where it is least outside (linear
# extrapolation), and one farther out the nearest vertex of that cell; the preconditioner stays symmetric positive
# definite either way, only its quality depends on this.
function prolongation(c, f)
    lo, hi = reduce((a, b) -> min.(a, b), c.x), reduce((a, b) -> max.(a, b), c.x)
    nb = max(1, round(Int, cbrt(length(c.cells) / 4)))
    Δ = (hi - lo) / nb
    bucket(x) = clamp.(floor.(Int, (x - lo) ./ Δ), 0, nb - 1)
    lists = [Int32[] for _ in 1:nb^3]
    for (e, cell) in enumerate(c.cells)
        bl = bucket(reduce((a, b) -> min.(a, b), c.x[cell]))
        bh = bucket(reduce((a, b) -> max.(a, b), c.x[cell]))
        for k in bl[3]:bh[3], j in bl[2]:bh[2], i in bl[1]:bh[1]
            push!(lists[1+i+nb*(j+nb*k)], e)
        end
    end
    n = length(f.x)
    cellof, weights = zeros(Int32, n), Vector{SVector{4,Float64}}(undef, n)
    Threads.@threads for v in 1:n
        x, b = f.x[v], bucket(f.x[v])
        best, bestmin, bestλ = 0, -Inf, zero(SVector{4,Float64})
        for reach in (0, 1), di in -reach:reach, dj in -reach:reach, dk in -reach:reach   # own bucket, then around
            bestmin ≥ -1e-12 && break
            (reach == 1 && di == dj == dk == 0) && continue
            i, j, k = b[1] + di, b[2] + dj, b[3] + dk
            (0 ≤ i < nb && 0 ≤ j < nb && 0 ≤ k < nb) || continue
            for e in lists[1+i+nb*(j+nb*k)]
                cell = c.cells[e]
                T = [c.x[cell[2]] - c.x[cell[1]] c.x[cell[3]] - c.x[cell[1]] c.x[cell[4]] - c.x[cell[1]]]
                l = T \ (x - c.x[cell[1]])
                λ = SA[1 - sum(l), l[1], l[2], l[3]]
                minimum(λ) > bestmin && ((best, bestmin, bestλ) = (e, minimum(λ), λ))
                bestmin ≥ -1e-12 && break
            end
        end
        best == 0 && error("no cell of the coarse mesh near vertex $v at $x")
        if bestmin < -0.5
            q = argmin([sum(abs2, c.x[w] - x) for w in c.cells[best]])
            bestλ = SVector{4,Float64}(ntuple(i -> i == q, 4))
        end
        cellof[v], weights[v] = best, bestλ
    end
    I, J, V = Int[], Int[], Float64[]
    for v in 1:n, q in 1:4
        abs(weights[v][q]) < 1e-13 && continue
        for k in 1:3
            push!(I, 3(v - 1) + k), push!(J, 3(c.cells[cellof[v]][q] - 1) + k), push!(V, weights[v][q])
        end
    end
    sparse(I, J, V, 3n, 3length(c.x))
end

# y = K x for a symmetric sparse K, threaded over the columns (column j of K is its row j)
function symmul!(y, K, x)
    rv, nz, cp = rowvals(K), nonzeros(K), SparseArrays.getcolptr(K)
    Threads.@threads for j in 1:size(K, 2)
        s = 0.0
        @inbounds for p in cp[j]:cp[j+1]-1
            s += nz[p] * x[rv[p]]
        end
        @inbounds y[j] = s
    end
    y
end

# Preconditioned conjugate gradients for K u = b, to |r| < rtol |b|; returns u and the number of iterations. B(r)
# applies the preconditioner.
function pcg(K, b, B; rtol = 1e-10, maxit = 2000)
    u, r, q = zeros(length(b)), copy(b), similar(b)
    z = B(r)
    p, rz = copy(z), r ⋅ z
    for it in 1:maxit
        symmul!(q, K, p)
        a = rz / (p ⋅ q)
        u .+= a .* p
        r .-= a .* q
        norm(r) < rtol * norm(b) && return u, it
        z = B(r)
        rz, rz0 = r ⋅ z, rz
        p .= z .+ (rz / rz0) .* p
    end
    error("PCG did not converge in $maxit iterations")
end

# the symmetric two-grid cycle: ν damped Jacobi sweeps, coarse correction P Kc⁻¹ Pᵀ, ν sweeps. The damping is
# 1/λmax(D⁻¹K) (largest eigenvalue by power iteration, with 5 % margin): with more, Jacobi amplifies the highest modes
# (λmax ≈ 3.5 on the bisected meshes) and the cycle is no longer positive definite.
function twogrid(K, Fc, P; ν = 2)
    D = Vector(diag(K))                                         # (diag of a sparse matrix is sparse)
    x, t, λ = [1 + sin(i) for i in 1:size(K, 1)], zeros(size(K, 1)), 0.0
    for _ in 1:30
        t .= symmul!(t, K, x) ./ D
        λ = norm(t) / norm(x)
        x .= t ./ norm(t)
    end
    d = 1 ./ (1.05λ .* D)
    function B(r)
        x = d .* r
        for _ in 2:ν
            x .+= d .* (r .- symmul!(t, K, x))
        end
        x .+= P * (Fc \ (P' * (r .- symmul!(t, K, x))))
        for _ in 1:ν
            x .+= d .* (r .- symmul!(t, K, x))
        end
        x
    end
end

# the compression problem along d on `fine`, by PCG with the two-grid cycle on `coarse`; also returns the iterations
function twogridsolve(fine, coarse, d)
    Xc, X = Field(coarse, P1, 3; dirichlet = platens(d)), Field(fine, P1, 3; dirichlet = platens(d))
    fc = freedofs(Xc)
    Fc = cholesky(Symmetric(assemble((u, v, _) -> σ(ε(u)) ⋅ ε(v), Xc, Xc)[fc, fc]))
    f, c = freedofs(X), fixeddofs(X)
    P = prolongation(coarse, fine)[f, fc]
    A = assemble((u, v, _) -> σ(ε(u)) ⋅ ε(v), X, X)
    uh = interpolate!(FEFunction(X), squeeze(d); dofs = c)
    K = A[f, f]
    uh.u[f], its = pcg(K, -(A[f, c] * uh.u[c]), twogrid(K, Fc, P))
    uh, A, its
end

# The checks of a solution: forces on the platens (equal and opposite, lateral parts, moment), the residual at the free
# dofs, Clapeyron's theorem (energy ½uᵀAu = ½uᵀr, the work of the platen forces, and the integral of σ:ε/2), for
# loading along d. Returns E*.
function forcecheck(mesh, uh, A, d)
    r = A * uh.u
    Ftop, Fbot = reaction(r, mesh, top(d)), reaction(r, mesh, bottom(d))
    l1, l2 = filter(!=(d), 1:3)
    M = sum(mesh.x[v] × SA[r[3v-2], r[3v-1], r[3v]] for v in eachindex(mesh.x))
    free, fixed = freedofs(uh.fields), fixeddofs(uh.fields)
    W, Wext = uh.u ⋅ r / 2, -δ * Ftop[d] / 2
    Wcells = assemble((w, _) -> σ(ε(w)) ⋅ ε(w) / 2, uh)
    say(sprintf("  forces (N): top (%.4e, %.4e, %.4e), bottom (%.4e, %.4e, %.4e); |top + bottom| / |F| = %.1e, " *
                "lateral/axial on top %.3f, %.3f; |moment| / (|F| S) = %.1e; |r_free| / |r_fixed| = %.1e",
                Ftop..., Fbot..., norm(Ftop + Fbot) / abs(Ftop[d]), Ftop[l1] / Ftop[d], Ftop[l2] / Ftop[d],
                norm(M) / (abs(Ftop[d]) * S), norm(r[free]) / norm(r[fixed])))
    say(sprintf("  energy: ½uᵀAu = %.6e N mm, ½F·δ = %.6e (rel. diff %.1e), ∫σ:ε/2 = %.6e (rel. diff %.1e)",
                W, Wext, W / Wext - 1, Wcells, Wcells / Wext - 1))
    modulus(Ftop, d)
end

# The fields for rendering: the stress per cell (P0, exact for P1) and its L2 projection onto P1 (smooth, nodal; the
# mass matrix solved by CG with its diagonal as preconditioner), written for the boundary surface (name_surface.vtu;
# cell values there from the cell at each boundary face) and, with `volume`, for the volume (name.vtu). Also says
# where the stresses are, and how finely the surface is triangulated.
function tilefields(mesh, uh, name; volume = false)
    Y, Q = Field(mesh, P1), Field(mesh, P0)
    M = assemble((u, v, _) -> u * v, Y, Y)
    dM = Vector(diag(M))
    project(q) = FEFunction(Y, first(pcg(M, assemble((w, v, _) -> q(σ(ε(w))) * v, uh, Y), r -> r ./ dM; rtol = 1e-10)))
    vols = assemble((v, _) -> v, Q)
    cellwise(q) = FEFunction(Q, assemble((w, v, _) -> q(σ(ε(w))) * v, uh, Q) ./ vols)
    szz(s) = s[3, 3]
    vm, vmc, sz, szc = project(vonmises), cellwise(vonmises), project(szz), cellwise(szz)
    volume && writevtk(joinpath(out, name), mesh; displacement = uh, von_mises = vm, von_mises_cell = vmc,
                       sigma_zz = sz, sigma_zz_cell = szc)
    _, tris, _, bcell = faces(mesh.x, mesh.cells)
    vs = unique(v for t in tris for v in t)
    new = zeros(Int, length(mesh.x))
    new[vs] = 1:length(vs)
    cells = [MeshCell(VTKCellTypes.VTK_TRIANGLE, new[collect(t)]) for t in tris]
    vtk_grid(joinpath(out, name * "_surface"), stack(mesh.x[vs]), cells) do vtk
        vtk["displacement", VTKPointData()] = reshape(uh.u, 3, :)[:, vs]
        vtk["von_mises", VTKPointData()] = vm.u[vs]
        vtk["sigma_zz", VTKPointData()] = sz.u[vs]
        vtk["von_mises_cell", VTKCellData()] = vmc.u[bcell]
        vtk["sigma_zz_cell", VTKCellData()] = szc.u[bcell]
    end
    # percentiles over the volume and over the surface (area-weighted), and where the largest stresses are
    function percentiles(values, weights)
        order = sortperm(values)
        cum = cumsum(weights[order]) / sum(weights)
        [values[order[min(searchsortedfirst(cum, q), length(cum))]] for q in (0.5, 0.9, 0.99, 0.999)]
    end
    area(t) = norm((mesh.x[t[2]] - mesh.x[t[1]]) × (mesh.x[t[3]] - mesh.x[t[1]])) / 2
    sm = surfacemeasures(mesh.x, tris)
    τ = 2sm.V / (sm.A - sm.faces)                              # wall thickness: volume / (half the sheet's area)
    ℓ = sum(norm(mesh.x[t[i]] - mesh.x[t[mod1(i + 1, 3)]]) for t in tris for i in 1:3) / 3length(tris)
    say(sprintf("  surface (%s_surface.vtu): %d triangles, %d per unit cell, mean edge %.4f mm; wall thickness " *
                "2V/A = %.3f mm = %.1f mean edges; unit cell %.1f mean edges", name, length(tris),
                length(tris) ÷ ncell^3, ℓ, τ, τ / ℓ, acell / ℓ))
    say(sprintf("  von Mises per cell (MPa), volume percentiles 50/90/99/99.9 %%: %.1f, %.1f, %.1f, %.1f; on the " *
                "surface: %.1f, %.1f, %.1f, %.1f; max %.1f; nodal (L2 projection): max %.1f, surface 99 %% %.1f",
                percentiles(vmc.u, vols)..., percentiles(vmc.u[bcell], area.(tris))..., maximum(vmc.u),
                maximum(vm.u), percentiles(vm.u[vs], ones(length(vs)))[3]))
    say(sprintf("  σ_zz per cell (MPa): %.1f to %.1f, volume percentiles 1/99 %%: %.1f, %.1f; volume mean of " *
                "|σ_zz| %.2f",
                extrema(szc.u)..., -percentiles(-szc.u, vols)[3], percentiles(szc.u, vols)[3],
                sum(abs.(szc.u) .* vols) / sum(vols)))
    for (rank, e) in enumerate(partialsortperm(vmc.u, 1:5; rev = true))
        say(sprintf("  cell with the %d. largest von Mises stress, %.1f MPa, at (%.2f, %.2f, %.2f)", rank, vmc.u[e],
                    (sum(mesh.x[mesh.cells[e]]) / 4)...))
    end
    nothing
end

# Richardson extrapolation from three (h, E) pairs, E = E∞ + C hᵖ: the rate p from the ratio of the differences (by
# bisection, the sizes need not be in a constant ratio), then E∞.
function richardson((h1, E1), (h2, E2), (h3, E3))
    q = (E1 - E2) / (E2 - E3)
    f(p) = (h1^p - h2^p) / (h2^p - h3^p) - q
    a, b = 0.1, 8.0
    f(a) * f(b) < 0 || return (NaN, NaN)
    for _ in 1:100
        m = (a + b) / 2
        f(a) * f(m) ≤ 0 ? (b = m) : (a = m)
    end
    p = (a + b) / 2
    p, E3 - (E2 - E3) / ((h2 / h3)^p - 1)
end

ρs = density(quick ? 100 : 400)
say(sprintf("\n== Sheet gyroid |g| ≤ %.2f, %d³ cells of %.1f mm: relative density %.5f (midpoint rule, %d³ " *
            "points per cell)", tg, ncell, acell, ρs, quick ? 100 : 400))
say("\n== Compression along x₃ on lattices of spacing h = S/m")
results, symmetry = [], []
coarse = nothing                                                # the finest lattice solved directly
for m in ms
    t = @elapsed (mesh, info) = gyroidmesh(m)
    mc = meshcheck(mesh)
    τ = 2mc.measures.V / (mc.measures.A - mc.measures.faces)   # wall thickness: volume / half the sheet's area
    say(sprintf("m = %d: h = %.4f mm, wall thickness 2V/A = %.3f mm = %.1f h, %d cells, %d vertices, %d dofs; " *
                "meshing %.0f s", m, info.h, τ, τ / info.h, mc.cells, mc.vertices, 3mc.vertices, t))
    say(sprintf("  mesh: %d vertices snapped, %d pushed (%d at defects), %d pieces, removed %.3f %% of the volume; " *
                "solid fraction of all pieces %.5f, kept %.5f (level set %.5f, %+.2f %%)", info.moved, info.pushed,
                info.defects, info.pieces, 100info.removed, info.ρall, mc.V / S^3, ρs, 100(mc.V / S^3 / ρs - 1)))
    say(sprintf("  cells: min mean ratio %.3f, %d below 0.1, dihedral angles %.1f° to %.1f°; non-conforming faces " *
                "%d, pieces %d", mc.minq, mc.poor, mc.angles..., mc.nonconforming, mc.pieces))
    say(sprintf("  boundary: open edges %d, misoriented %d, pinched vertices %d, pieces %d, genus %d; encloses %.5f " *
                "mm³, cells %.5f mm³; platen areas %.4f (bottom), %.4f (top) mm²", mc.surface.open,
                mc.surface.flipped, mc.surface.pinches, mc.surface.pieces, 1 - mc.surface.χ ÷ 2, mc.measures.V, mc.V,
                mc.measures.bottom, mc.measures.top))
    Es = zeros(3)
    for d in (m in symmetric ? (3, 1, 2) : (3,))
        if m ≤ direct
            t = @elapsed (uh, A) = elasticity(mesh, platens(d), squeeze(d))
            say(sprintf("  along x%d: Cholesky %.0f s, nonzeros: matrix %.3g, factor %.3g", d, t, factor[]...))
        else
            t = @elapsed (uh, A, its) = twogridsolve(mesh, coarse, d)
            say(sprintf("  along x%d: PCG (two-grid with the lattice m = %d) %d iterations, %.0f s", d, direct, its, t))
        end
        Es[d] = forcecheck(mesh, uh, A, d)
        say(sprintf("  E* along x%d = %.3f MPa, E*/E = %.5f", d, Es[d], Es[d] / E))
        d == 3 && tilefields(mesh, uh, m == ms[end] ? "gyroid" : "gyroid_m$m"; volume = m == ms[end])
        uh = A = nothing
        GC.gc()
    end
    m == direct && (global coarse = mesh)
    push!(results, (; m, info.h, τ, mc.cells, dofs = 3mc.vertices, Es = Es[3], ρ = mc.V / S^3))
    m in symmetric && push!(symmetry, (m, Es))
    mesh = nothing
    GC.gc()
end

say("\n== Convergence of E* along x₃")
# rate from three successive meshes: log of the ratio of successive differences over the log of the size ratio
rate(E1, E2, E3, h2, h3) = (q = (E1 - E2) / (E2 - E3); q > 0 ? log(q) / log(h2 / h3) : NaN)
say("    m    h (mm)    τ/h      cells       dofs    E* (MPa)    ρ*/ρs   rate")
for (k, s) in enumerate(results)
    q = k < 3 ? "" : sprintf("%6.2f", rate(results[k-2].Es, results[k-1].Es, s.Es, results[k-1].h, s.h))
    say(sprintf("%5d  %8.4f  %5.1f  %9d  %9d  %10.3f  %7.5f  ", s.m, s.h, s.τ / s.h, s.cells, s.dofs, s.Es, s.ρ), q)
end
prich, Erich = richardson([(s.h, s.Es) for s in results[end-2:end]]...)
say(sprintf("Richardson from the three finest lattices: rate %.2f, E* = %.3f MPa; the finest lattice is %+.2f %% off",
            prich, Erich, 100(results[end].Es / Erich - 1)))
# Least-squares fits E = E∞ + C hᵖ to the four finest lattices with p = 1 and p = 2 bracket the limit (the bonded rims
# are singular, so the rate need not be 2); the midpoint is the estimate used below.
function lsfit(p)
    fit = results[max(1, end - 3):end]
    x, y = [s.h^p for s in fit], [s.Es for s in fit]
    x̄, ȳ = sum(x) / length(x), sum(y) / length(y)
    C = sum((x .- x̄) .* (y .- ȳ)) / sum(abs2, x .- x̄)
    ȳ - C * x̄, maximum(abs, y .- (ȳ - C * x̄ .+ C .* x))
end
(Elo, rlo), (Ehi, rhi) = lsfit(1), lsfit(2)
Emid = (Elo + Ehi) / 2
say(sprintf("least squares over the %d finest lattices: rate 1 gives E* = %.2f MPa (largest residual %.2f), rate 2 " *
            "gives %.2f MPa (%.2f). E* = %.1f ± %.1f MPa; the finest lattice (the tile) is %+.1f %% to %+.1f %% off",
            min(4, length(results)), Elo, rlo, Ehi, rhi, Emid, abs(Ehi - Elo) / 2,
            100(results[end].Es / max(Elo, Ehi) - 1), 100(results[end].Es / min(Elo, Ehi) - 1)))


say("\n== Cubic symmetry: E* along the three axes (the specimen is invariant under x₁ → x₂ → x₃ → x₁)")
for (m, Es) in symmetry
    say(sprintf("m = %d: E* = %.3f, %.3f, %.3f MPa along x₁, x₂, x₃; largest deviation from the mean %.2e", m, Es...,
                maximum(abs, Es ./ (sum(Es) / 3) .- 1)))
end

# The bonded platens make the stress singular along the rims of the cut sections on them, where the clamped face meets
# the free strut surface. Its share of the error: E* on one lattice with the cells at the platens bisected s more times
# (a mesh graded towards the platen planes); the differences fall off, and their sum estimates the error from the rims.
function graded(mesh, s)
    while true
        marked = findall(e -> mesh.gen[e] < s && any(v -> bottom(3)(mesh.x[v]) || top(3)(mesh.x[v]), mesh.cells[e]),
                         eachindex(mesh.cells))
        isempty(marked) && return mesh
        mesh = first(refine(mesh, marked))
    end
end
const mg = quick ? 24 : 71
say("\n== Platen rims: lattice m = $mg, graded towards the platens by s more bisections there")
let base = first(gyroidmesh(mg))
    for s in (0, 3, 6)
        gmesh = graded(base, s)
        uh, A = elasticity(gmesh, platens(3), squeeze(3))
        say(sprintf("s = %d: %d cells, %d dofs, E* = %.4f MPa", s, length(gmesh.cells), 3length(gmesh.x),
                    modulus(reaction(A * uh.u, gmesh, top(3)), 3)))
    end
end

say("\n== Published scaling of sheet gyroids")
ρrel = results[end].ρ
say(sprintf("ρ*/ρs = %.4f: E*/Es = %.4f (extrapolated; %.4f to %.4f) against 0.9 (ρ*/ρs)^1.58 = %.4f " *
            "(Ti-6Al-4V sheet gyroids, Bioengineering 9, 504, 2022): ratio %.2f", ρrel, Emid / E, min(Elo, Ehi) / E,
            max(Elo, Ehi) / E, 0.9ρrel^1.58, Emid / E / (0.9ρrel^1.58)))

say(sprintf("\nrun time %.0f s, peak memory (max RSS) %.1f GB, %d threads", time() - t0, Sys.maxrss() / 2^30,
            Threads.nthreads()))
write(joinpath(out, "checks.txt"), take!(report))

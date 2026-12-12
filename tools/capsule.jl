# The bow shock in front of an Orion-like capsule at Mach 10 in perfect-gas air: inviscid, axisymmetric at zero angle of
# attack, first-order finite volumes with MicroFE.jl on anisotropic meshes adapted by SimplexAdapt.jl. Computes the
# (x, r) half plane, r ≥ 0; revolved about the x axis it is the 3D flow. It makes a header tile of schmaeke.dev.
#
#     cd tools && julia --project=. -t 4 capsule.jl
#
# Euler equations in cylindrical coordinates, U = (ρ, ρu, ρv, E) with u along the axis x and v radial, F(U) the planar
# flux in (x, r), p = (γ - 1)(E - ρ|u|²/2):
#     d/dt ∫_K U r dA + ∮_∂K r F(U)⋅n ds = ∫_K (0, 0, p, 0) dA.
# HLL flux with Davis' wave speeds on the facets, the one-point (midpoint) rule for the r weight, which is then exact
# for straight facets: ∮_∂K r n ds = (0, |K|), so a uniform state is an exact steady solution (checked). On the axis
# r = 0 the weight vanishes; slip wall on the capsule, freestream at the inflow (left) and top, extrapolation at the
# outflow (right). Steady state by pseudo-transient Newton steps with exact Jacobians (ForwardDiff), local time steps
# that grow to Newton's method, and a per-cell under-relaxation that keeps density and pressure positive. It starts from
# the stagnation state behind the normal shock in front of the heat shield and gas at rest behind the capsule; the
# near-vacuum that the impulsive start would leave at the base is the hard part of the solve, not the forebody.
#
# Freestream: M = 10, γ = 1.4, nondimensional with ρ∞ = 1, c∞ = 1 (p∞ = 1/γ, u∞ = 10) and the maximum diameter D = 1:
# the conditions of NASA Langley's 31-Inch Mach 10 Air Tunnel, where Orion models were tested; no real-gas effects.
# Geometry: the smooth, axisymmetric baseline Orion crew module of Bibb, Walker, Brauckmann, Robinson, "Development of
# the Orion Crew Module Static Aerodynamic Database, Part I: Hypersonic", 29th AIAA Applied Aerodynamics Conference,
# 2011 (NTRS 20110013644), Fig. 3: D = 198 in, spherical heat shield R 237.6 in (1.2 D), toroidal shoulder R 9.9 in
# (0.05 D), conical backshell of half angle 32.5°, flat back face at 130 in from the nose with a corner radius of 2 in.
#
# Mesh: Gmsh mesh of the domain (-0.6, 2.2) × (0, 2.4) around the capsule (nose at the origin; the capsule is a polygon
# with one boundary tag per facet of its curved parts, so that SimplexAdapt keeps them planar), then cycles of: steady
# solve, metric from the recovered Hessian of the density (L^4, scaled to a target number of cells), adaptation. The
# target doubles from level to level (5000 to 160 000 cells), and all sizes (also the smallest) scale with it, except in
# the near wake, which keeps cells of at least 0.004 D so that it stays steady; the checks compare the levels. A seventh
# level (320 000 cells) did not reach a steady state, and its solves need more than 14 GB.
#
# Output in tools/output/capsule (or $OUT): final.vtu (density, pressure, Mach number per vertex, averaged, and per
# cell, the mesh; x axial, y = r radial: revolve about the x axis), level_<k>.vtu per level, checks.txt, levels.txt,
# surface.txt (wall pressure on the forebody), stagnation_line.txt, log.txt. About 20 min on 4 threads.
using MicroFE, SimplexAdapt, StaticArrays, LinearAlgebra, SparseArrays, WriteVTK, Printf

BLAS.set_num_threads(Threads.nthreads())

env(k, v) = parse(Float64, get(ENV, k, string(v)))
const OUT = mkpath(get(ENV, "OUT", joinpath(@__DIR__, "output", "capsule")))

const γ, Ma = 1.4, 10.0
const Xmin, Xmax, Rtop = -0.6, env("XMAX", 2.2), env("RTOP", 2.4)
const LEVELS = parse.(Float64, split(get(ENV, "LEVELS", "5e3,1e4,2e4,4e4,8e4,1.6e5"), ','))
const HMIN0 = env("HMIN", 2.5e-4 * sqrt(2))        # smallest size at the last level; ∝ N^(-1/2) at the others
const Hmax, ARmax, Pnorm = env("HMAX", 0.25), env("AR", 100.0), env("P", 4.0)

# geometry (lengths in D): heat shield, shoulder and aft corner radii, length, backshell half angle
const Rn, Rsh, Rac, L, θc = 237.6 / 198, 9.9 / 198, 2.0 / 198, 130.0 / 198, deg2rad(32.5)
const ε = asin((0.5 - Rsh) / (Rn - Rsh))                       # heat-shield half angle, 23.04°
const Csh = SA[Rn - (Rn - Rsh) * cos(ε), 0.5 - Rsh]             # shoulder centre
const ncone = SA[sin(θc), cos(θc)]                               # outward normal of the backshell cone
const T2 = Csh + Rsh * ncone                                     # shoulder–cone tangent point
const Cac = SA[L - Rac, T2[2] - (Rac + ncone[1] * (L - Rac - T2[1])) / ncone[2]]   # aft-corner centre
const Nh, Ns, Na = 120, 40, 6                                    # polygon facets: heat shield, shoulder, aft corner
const αsh, αac = (ε, π / 2 + θc), (π / 2 + θc, 1.0π)            # arc angles, from the upstream direction
arc(C, R, α) = C + R * SA[-cos(α), sin(α)]
heatshield(φ) = SA[Rn * (1 - cos(φ)), Rn * sin(φ)]
# the polygon of the capsule from the nose (0, 0) to the base on the axis (L, 0); cone and back face are straight
function body()
    p = [heatshield(ε * k / Nh) for k in 0:Nh]
    append!(p, [arc(Csh, Rsh, αsh[1] + (αsh[2] - αsh[1]) * k / Ns) for k in 1:Ns])
    append!(p, [arc(Cac, Rac, αac[1] + (αac[2] - αac[1]) * k / Na) for k in 0:Na])
    push!(p, SA[L, 0.0])
end
const BODY = body()

# conserved variables; freestream ρ = 1, c = 1
conserved(ρ, u, p) = SA[ρ, ρ * u[1], ρ * u[2], p / (γ - 1) + ρ * (u ⋅ u) / 2]
pressure(U) = (γ - 1) * (U[4] - (U[2]^2 + U[3]^2) / 2U[1])
const U∞, p∞, H∞ = conserved(1.0, SA[Ma, 0.0], 1 / γ), 1 / γ, 1 / (γ - 1) + Ma^2 / 2

function flux(U, n)
    p, uₙ = pressure(U), (U[2] * n[1] + U[3] * n[2]) / U[1]
    SA[U[1] * uₙ, U[2] * uₙ + p * n[1], U[3] * uₙ + p * n[2], (U[4] + p) * uₙ], uₙ, sqrt(γ * p / U[1])
end
function hll(U, V, n)
    (F, u, c), (G, v, d) = flux(U, n), flux(V, n)
    a, b = min(u - c, v - d, zero(u)), max(u + c, v + d, zero(u))
    (b * F - a * G + a * b * (V - U)) / (b - a)
end
function speed(U, V, n)
    (_, u, c), (_, v, d) = flux(U, n), flux(V, n)
    max(abs(u) + c, abs(v) + d)
end
# boundaries by position: freestream at the inflow and the top, inside state at the outflow, else wall (the capsule, and
# the axis, where the weight r vanishes). Wall flux: only the pressure, with the acoustic correction for inflow into it.
isfar(x) = x[1] < Xmin + 1e-9 || x[1] > Xmax - 1e-9 || x[2] > Rtop - 1e-9
ghost(U, x) = x[1] > Xmax - 1e-9 ? U : oftype(U, U∞)
function wallflux(U, n)
    p, uₙ = pressure(U), (U[2] * n[1] + U[3] * n[2]) / U[1]
    pw = p + U[1] * sqrt(γ * p / U[1]) * max(uₙ, zero(uₙ))
    SA[zero(pw), pw * n[1], pw * n[2], zero(pw)]
end
res_int(u, v, (; x, n)) = x[2] * hll(inside(u), outside(u), n) ⋅ jump(v)
res_bnd(u, v, (; x, n)) = x[2] * (isfar(x) ? hll(u, ghost(u, x), n) : wallflux(u, n)) ⋅ v
res_src(u, v, _) = -pressure(u) * v[3]

# ------------------------------------------------------------------------------------------------------------------
# meshes: the initial mesh from Gmsh, classification of the boundary facets

function initialmesh()
    geo = joinpath(OUT, "initial.geo")
    pts = vcat([SA[Xmin, 0.0]], BODY, [SA[Xmax, 0.0], SA[Xmax, Rtop], SA[Xmin, Rtop]])
    n = length(pts)
    io = IOBuffer()
    for (i, p) in enumerate(pts)
        @printf(io, "Point(%d) = {%.17g, %.17g, 0};\n", i, p[1], p[2])
    end
    for i in 1:n
        println(io, "Line($i) = {$i, $(mod1(i + 1, n))};")
    end
    println(io, "Curve Loop(1) = {", join(1:n, ", "), "};\nPlane Surface(1) = {1};")
    println(io, "Field[1] = Distance; Field[1].CurvesList = {", join(2:length(BODY), ", "), "};")
    println(io, "Field[1].Sampling = 20;")
    print(io, """
    Field[2] = Threshold; Field[2].InField = 1; Field[2].SizeMin = 0.01; Field[2].SizeMax = 0.2;
    Field[2].DistMin = 0.02; Field[2].DistMax = 1.5;
    Background Field = 2;
    Mesh.MeshSizeExtendFromBoundary = 0; Mesh.MeshSizeFromPoints = 0; Mesh.MeshSizeFromCurvature = 0;
    """)
    write(geo, take!(io))
    run(pipeline(`gmsh $geo -2 -format msh41 -o $(joinpath(OUT, "initial.msh"))`, stdout = devnull))
    m = readmesh(joinpath(OUT, "initial.msh"))
    m.x, m.cells
end

# tag of a boundary facet with midpoint m: one per facet of the polygon on the curved parts, so that every tag is planar
function facettag(m)
    m[2] < 1e-9 && return m[1] < 0 ? 1 : 2                                   # axis
    m[1] < Xmin + 1e-9 && return 3
    m[1] > Xmax - 1e-9 && return 4
    m[2] > Rtop - 1e-9 && return 5
    φ = atan(m[2], Rn - m[1])
    abs(norm(m - SA[Rn, 0.0]) - Rn) < 1e-4 && φ < ε && return 100 + clamp(floor(Int, φ / ε * Nh), 0, Nh - 1)
    for (C, R, (a, b), N, base) in ((Csh, Rsh, αsh, Ns, 1000), (Cac, Rac, αac, Na, 2000))
        d = m - C
        α = atan(d[2], -d[1])
        abs(norm(d) - R) < 1e-2R && a < α < b && return base + clamp(floor(Int, (α - a) / (b - a) * N), 0, N - 1)
    end
    abs(m[1] - L) < 1e-9 && return 30                                        # back face
    abs(ncone ⋅ (m - T2)) < 1e-9 || error("boundary facet at $m not classified")
    20                                                                        # backshell cone
end
iswallt(t) = t >= 20

# boundary facets with their tags, the adjacent cell and the normal out of the fluid
function boundaryfacets(x, cells)
    own = Dict{NTuple{2,Int32},Tuple{Int,Int}}()
    for (e, c) in enumerate(cells), (i, j, k) in ((1, 2, 3), (2, 3, 1), (3, 1, 2))
        key = minmax(c[i], c[j])
        haskey(own, key) ? delete!(own, key) : (own[key] = (e, c[k]))
    end
    facets, tags, cell, normal = SVector{2,Int32}[], Int[], Int[], SVector{2,Float64}[]
    for ((a, b), (e, k)) in own
        t = x[b] - x[a]
        n = normalize(SA[t[2], -t[1]])
        n ⋅ (x[k] - x[a]) > 0 && (n = -n)
        push!(facets, SVector(a, b)); push!(tags, facettag((x[a] + x[b]) / 2)); push!(cell, e); push!(normal, n)
    end
    (; facets, tags, cell, normal)
end

# ------------------------------------------------------------------------------------------------------------------
# the implicit pseudo-transient solve

struct Disc{M,X,Q,J}
    mesh::M
    X::X
    Q::Q
    J::J
    r::Vector{Float64}
    nb::Vector{Vector{Int}}             # neighbours of each cell
end
function discretization(mesh)
    X, own, nb = Field(mesh, P0, 4), Dict{NTuple{2,Int32},Int}(), [Int[] for _ in mesh.cells]
    for (k, c) in enumerate(mesh.cells), (i, j) in ((1, 2), (2, 3), (3, 1))
        l = pop!(own, minmax(c[i], c[j]), 0)
        l == 0 ? (own[minmax(c[i], c[j])] = k) : (push!(nb[k], l); push!(nb[l], k))
    end
    J = sparsity(X, X; on = (Cells(), Interior(), Boundary()))
    Disc(mesh, X, Field(mesh, P0), J, zeros(4length(mesh.cells)), nb)
end

function residual_jacobian!(d, U)
    fill!(nonzeros(d.J), 0); fill!(d.r, 0)
    linearize!(d.J, d.r, res_int, U, d.X; on = Interior(), degree = 1)
    linearize!(d.J, d.r, res_bnd, U, d.X; on = Boundary(), degree = 1)
    linearize!(d.J, d.r, res_src, U, d.X; on = Cells(), degree = 1)
    d.r
end
# per cell: Σ over facets of r × wave speed × length (the r-weighted volume over the local time step, times CFL)
function speeds(d, U)
    s = assemble((u, v, (; x, n)) -> x[2] * speed(inside(u), outside(u), n) * (inside(v) + outside(v)), U, d.Q;
                 on = Interior(), degree = 1)
    assemble!(s, (u, v, (; x, n)) -> x[2] * speed(u, isfar(x) ? ghost(u, x) : u, n) * v, U, d.Q;
              on = Boundary(), degree = 1)
    s
end

const ρfloor, pfloor = 1e-6, 1e-6 / γ
const LIMOK = Int(env("LIMOK", 3))
view4(u, k) = SVector{4}(view(u, 4k-3:4k))
function steady!(u, d; maxit = 80, tol = 1e-6, cfl0 = 1.0, cflmax = 1e4, growth = 1.4, rref = nothing, say = println)
    U = FEFunction(d.X, u)
    r0, iters, rn, cfl = 0.0, 0, 0.0, cfl0
    rbest, ubest, reverts = Inf, copy(u), 0
    for it in 1:maxit
        iters = it
        r = residual_jacobian!(d, U)
        rn = norm(r)
        it == 1 && (r0 = something(rref, rn))       # rref: the reference residual of an earlier attempt
        rn < tol * r0 && break
        # safeguard: the best iterate is kept; on a blow-up (residual 10⁴ times the best, or not finite) the solve
        # returns to it with a tenth of the CFL number
        if rn < rbest
            rbest = rn; ubest .= u
        elseif !isfinite(rn) || rn > 1e4 * rbest
            reverts += 1
            say(@sprintf("      it %3d  res %.2e: blow-up, back to the best iterate (res %.2e) with CFL %.1e",
                         it, rn / r0, rbest / r0, max(cfl / 10, 0.5)))
            u .= ubest; U.u .= u; cfl = max(cfl / 10, 0.5)
            reverts > 5 ? break : continue
        end
        s = speeds(d, U)
        A = d.J.matrix + Diagonal(repeat(s ./ cfl; inner = 4))
        du = lu(A) \ (-r)
        # per-cell under-relaxation: density and pressure fall by at most 70 % in one step. A cell that would still fall
        # below the floors (transient near-vacuum; the floors are inactive at convergence: checked) gets the mean of its
        # admissible neighbours, which is admissible too (pressure is concave in U). The CFL number grows fast while no
        # cell is limited, slowly while at most LIMOK are (a few cells at the far-field shock flip back and forth), and
        # is cut back as soon as more are.
        limited, n = 0, length(u) ÷ 4
        bad = falses(n)
        for k in 1:n
            old, δ = view4(u, k), view4(du, k)
            θ = 1.0
            while θ > 1e-6
                new = old + θ * δ
                new[1] >= 0.3old[1] && pressure(new) >= 0.3pressure(old) && break
                θ /= 2
            end
            v = old + θ * δ
            θ < 1 && (limited += 1)
            bad[k] = v[1] < ρfloor || pressure(v) < pfloor
            du[4k-3:4k] .= v
        end
        for k in findall(bad)
            good = filter(j -> !bad[j], d.nb[k])
            du[4k-3:4k] .= isempty(good) ? conserved(ρfloor, SA[0.0, 0.0], pfloor) :
                                           sum(j -> view4(du, j), good) / length(good)
        end
        floored = count(bad)
        u .= du
        U.u .= u
        cfl = limited == 0 ? min(cfl * growth, cflmax) : limited <= LIMOK ? min(cfl * 1.1, cflmax) : max(cfl / 2, 0.5)
        it % 10 == 0 && say(@sprintf("      it %3d  res %.2e  cfl %.1e  limited %d  floored %d",
                                     it, rn / r0, cfl, limited, floored))
    end
    r = residual_jacobian!(d, U)
    rf = norm(r)
    if rf > rbest                      # ended worse than the best iterate: return that one
        u .= ubest; U.u .= u
        r = residual_jacobian!(d, U); rf = norm(r)
    end
    atfloor = [k for k in eachindex(d.mesh.cells) if u[4k-3] <= 1.001ρfloor || pressure(view4(u, k)) <= 1.001pfloor]
    # where the residual is largest, and the cells at the floors
    cen(k) = sum(d.mesh.x[d.mesh.cells[k]]) / 3
    kmax = argmax(k -> norm(view(r, 4k-3:4k)), eachindex(d.mesh.cells))
    say(@sprintf("   solved: %d iters, res %.2e (rel %.2e), largest at (%.3f, %.3f), cells at the floors: %d %s, \
                 min ρ %.3e", iters, rf, rf / r0, cen(kmax)..., length(atfloor),
                 join((@sprintf("(%.3f, %.3f)", cen(k)...) for k in atfloor[1:min(3, end)]), " "), minimum(u[1:4:end])))
    U, (; iters, r0, rf, nfloor = length(atfloor))
end

# ------------------------------------------------------------------------------------------------------------------
# metric from the density: recovered Hessian, L^p metric scaled to the target cell count, size and stretch limits

area(x, c) = abs(det(hcat(x[c[2]] - x[c[1]], x[c[3]] - x[c[1]]))) / 2
function vertexaverage(x, cells, f)
    w, v = zeros(length(x)), zeros(length(x))
    for (e, c) in enumerate(cells)
        a = area(x, c)
        for i in c; w[i] += a; v[i] += a * f[e]; end
    end
    v ./ w, w ./ 3
end
gradP1(x, c, f) = inv(hcat(x[c[2]] - x[c[1]], x[c[3]] - x[c[1]]))' * SA[f[c[2]] - f[c[1]], f[c[3]] - f[c[1]]]
function recover(x, cells, f)
    g, w = fill(SVector(0.0, 0.0), length(x)), zeros(length(x))
    for c in cells
        a, grad = area(x, c), gradP1(x, c, f)
        for i in c; g[i] += a * grad; w[i] += a; end
    end
    g ./ w
end
function hessian(x, cells, f)
    g = recover(x, cells, f)
    H1, H2 = recover(x, cells, first.(g)), recover(x, cells, last.(g))
    [(h = (H1[i][2] + H2[i][1]) / 2; SMatrix{2,2}(H1[i][1], h, h, H2[i][2])) for i in eachindex(x)]
end

# distance to the capsule polygon
function bodydistance(p)
    d = Inf
    for k in 1:length(BODY)-1
        a, b = BODY[k], BODY[k+1]
        t = clamp((p - a) ⋅ (b - a) / ((b - a) ⋅ (b - a)), 0, 1)
        d = min(d, norm(p - a - t * (b - a)))
    end
    d
end
# size ceiling at distance d from the capsule, scaled by s ∝ N^(-1/2): the subsonic layer, where the density varies
# little, is refined with the level too. The polygon facets (0.0017 to 0.004 on the curved parts) can only be split.
hwall(d, s) = min(s * (0.006 + 0.1d), Hmax)
# The near wake behind the base (below a line well inside the bow shock) keeps cells of at least HWAKE at all levels:
# finer, the shear layer from the aft corner becomes unsteady (Kelvin–Helmholtz) and the steady solve diverges, as it
# did at 300 000 cells. The forebody does not see the wake (supersonic flow leaves the shoulder: checked).
const HWAKE = env("HWAKE", 0.004)
inwake(p) = p[1] > L - 0.02 && p[2] < 0.5 + 0.25 * (p[1] - L)

function metrictarget(x, cells, ρ; N, hmin, s)
    v, dual = vertexaverage(x, cells, ρ)
    Hs = hessian(x, cells, v)
    dist = bodydistance.(x)
    shape = map(Hs) do H
        e = eigen(Symmetric(H))
        λ = max.(abs.(e.values), 1e-8)
        Hf = e.vectors * Diagonal(λ) * e.vectors'
        det(Hf)^(-1 / (2Pnorm + 2)) * Hf
    end
    clamped(c) = map(eachindex(x)) do i
        e = eigen(Symmetric(c * shape[i]))
        h = inwake(x[i]) ? max(hmin, HWAKE) : hmin
        λ = clamp.(e.values, 1 / max(hwall(dist[i], s), h)^2, 1 / h^2)
        λ = max.(λ, maximum(λ) / ARmax^2)
        e.vectors * Diagonal(λ) * e.vectors'
    end
    Ncells(M) = sum(dual[i] * sqrt(det(M[i])) for i in eachindex(x)) / (√3 / 4)
    lo, hi = 1e-6, 1e8
    for _ in 1:60
        c = sqrt(lo * hi)
        Ncells(clamped(c)) < N ? (lo = c) : (hi = c)
    end
    M = clamped(sqrt(lo * hi))
    M, Ncells(M)
end

# ------------------------------------------------------------------------------------------------------------------
# quantities of interest: on the stagnation line and on the forebody wall

# normal shock at Ma, and Rayleigh's pitot formula for the stagnation pressure behind it
const ρ2RH = (γ + 1) * Ma^2 / ((γ - 1) * Ma^2 + 2)
const p2RH = 1 + 2γ / (γ + 1) * (Ma^2 - 1)
const p02 = ((γ + 1) * Ma^2 / 2)^(γ / (γ - 1)) / ((2γ * Ma^2 - (γ - 1)) / (γ + 1))^(1 / (γ - 1))
const STATIONS = (0.2, 0.4, 0.6, 0.8, 0.9)             # r / (D/2) on the heat shield

polyfit(xs, ys, n) = (c = [x^j for x in xs, j in 0:n] \ ys; t -> sum(c[j+1] * t^j for j in 0:n))
# density and pressure on the axis; h is the smallest cell size (the shock is a few of them wide)
function stagnationline(U, h)
    xs = range(-0.5, -1e-7, 5001)
    V = evaluate(U, [SA[t, 1e-7] for t in xs])
    ρs, ps = [v[1] for v in V], [pressure(v) / p∞ for v in V]
    ρmid = (1 + ρ2RH) / 2
    i = findfirst(>(ρmid), ρs)
    xshock = xs[i-1] + (ρmid - ρs[i-1]) / (ρs[i] - ρs[i-1]) * step(xs)
    Δ = -xshock
    # the state behind the shock: straight lines through the profile from 4 to 16 smallest sizes behind the crossing,
    # extrapolated back to it; and quadratics through the layer between shock and wall, extrapolated to both
    near = [k for k in eachindex(xs) if xshock + 4h <= xs[k] <= xshock + 16h]
    sel = [k for k in eachindex(xs) if xshock + 0.15Δ <= xs[k] <= -0.05Δ]
    fρ, fp = polyfit(xs[sel], ρs[sel], 2), polyfit(xs[sel], ps[sel], 2)
    (; Δ, ρ2 = polyfit(xs[near], ρs[near], 1)(xshock), p2 = polyfit(xs[near], ps[near], 1)(xshock),
     ρ2fit = fρ(xshock), p2fit = fp(xshock), pstagfit = fp(0.0), xs, ρs, ps)
end

# wall pressure (as in the wall flux) and data of the wall facets
function wallpressure(x, bf, u)
    map(findall(iswallt, bf.tags)) do k
        a, b = x[bf.facets[k]]
        U = SVector{4}(view(u, 4bf.cell[k]-3:4bf.cell[k]))
        pw = wallflux(U, bf.normal[k]) ⋅ SA[0, bf.normal[k][1], bf.normal[k][2], 0]
        (; a, b, m = (a + b) / 2, len = norm(b - a), n = bf.normal[k], tag = bf.tags[k], p = pw)
    end
end
# forebody: the heat shield and the shoulder up to the largest radius
forebody(w) = filter(f -> 100 <= f.tag < 2000 && f.m[1] <= Csh[1], w)
function forebodyquantities(x, bf, u)
    fb = forebody(wallpressure(x, bf, u))
    pstag = fb[argmin([f.m[2] for f in fb])].p / p∞
    st = map(STATIONS) do s
        r = s / 2
        k = findfirst(f -> min(f.a[2], f.b[2]) <= r <= max(f.a[2], f.b[2]), fb)
        fb[k].p / p∞
    end
    # forebody pressure drag coefficient, reference area π D²/4, q∞ = ρ∞ u∞² / 2
    cd = sum((f.p - p∞) * f.n[1] * 2π * f.m[2] * f.len for f in fb) / (Ma^2 / 2 * π / 4)
    (; pstag, st, cd, fb)
end

# total enthalpy in the forebody shock layer: cells ahead of the largest radius behind the shock, with and without the
# cells in the shock (where the vertex-averaged densities of a cell differ by more than 5 %)
function enthalpy(x, cells, u)
    ρ = u[1:4:end]
    H = [(u[4k] + pressure(view4(u, k))) / ρ[k] / H∞ - 1 for k in eachindex(cells)]
    vavg, _ = vertexaverage(x, cells, ρ)
    layer = [k for k in eachindex(cells) if sum(x[cells[k]])[1] / 3 <= Csh[1] && ρ[k] > 1.01]
    smooth = [k for k in layer if maximum(vavg[cells[k]]) / minimum(vavg[cells[k]]) < 1.05]
    rms(v) = sqrt(sum(abs2, v) / length(v))
    (; nlayer = length(layer), maxall = maximum(abs, H[layer]), rmsall = rms(H[layer]), nsmooth = length(smooth),
     maxsmooth = maximum(abs, H[smooth]), rmssmooth = rms(H[smooth]))
end

quantile(v, q) = sort(v)[clamp(round(Int, q * length(v)), 1, length(v))]
stretch(x, c) = (e = (x[c[2]] - x[c[1]], x[c[3]] - x[c[2]], x[c[1]] - x[c[3]]); maximum(norm, e)^2 / (2area(x, c)))

# ------------------------------------------------------------------------------------------------------------------
# main loop

function main()
    t0 = time()
    log = open(joinpath(OUT, "log.txt"), "w")
    say(a...) = (println(stdout, a...); println(log, a...); flush(log))
    say("M = $Ma, levels $LEVELS, hmin $HMIN0 (last level), hmax $Hmax, AR $ARmax, p $Pnorm, ",
        Threads.nthreads(), " threads")
    say(@sprintf("geometry: ε = %.3f°, shoulder centre (%.5f, %.5f), cone (%.5f, %.5f) to (%.5f, %.5f), \
                  base radius %.5f",
                 rad2deg(ε), Csh..., T2..., (Cac + Rac * ncone)..., Cac[2]))

    x, cells = initialmesh()
    mesh = Mesh(x, cells; colors = nothing)
    x, cells = mesh.x, mesh.cells
    bf = boundaryfacets(x, cells)
    say("initial mesh: $(length(x)) vertices, $(length(cells)) cells, $(length(unique(bf.tags))) boundary tags")
    d = discretization(mesh)

    # check 1: the uniform freestream is a steady solution of the interior discretization (the wall excepted, where it
    # is not): residual per cell relative to the sum of the magnitudes of its terms
    u = reduce(vcat, fill(U∞, length(cells)))
    r = copy(residual_jacobian!(d, FEFunction(d.X, u)))
    scale = assemble((u, v, (; x, n)) -> x[2] * norm(hll(inside(u), outside(u), n)) * (inside(v) + outside(v)),
                     FEFunction(d.X, u), d.Q; on = Interior(), degree = 1) .+
            assemble((u, v, _) -> pressure(u) * v, FEFunction(d.X, u), d.Q; degree = 1)
    atwall = falses(length(cells)); atwall[bf.cell[iswallt.(bf.tags)]] .= true
    fs = maximum(k -> atwall[k] ? 0.0 : maximum(abs, view(r, 4k-3:4k)) / scale[k], eachindex(cells))
    fsr = maximum(k -> atwall[k] ? 0.0 : abs(r[4k-1]) / scale[k], eachindex(cells))
    nax = count(k -> !atwall[k] && any(i -> x[i][2] == 0, cells[k]), eachindex(cells))
    freestream = @sprintf("%.2e (radial momentum alone %.2e), over %d cells not at the wall, %d of them at the axis",
                          fs, fsr, count(!, atwall), nax)
    say("freestream preservation: max relative residual ", freestream)

    # initial state, against a violent impulsive start: gas at the stagnation state behind a normal shock between a
    # guess of the bow shock and the forebody, gas at rest in the shadow of the capsule, freestream elsewhere
    M2² = (1 + (γ - 1) / 2 * Ma^2) / (γ * Ma^2 - (γ - 1) / 2)
    stag = conserved(ρ2RH * (1 + (γ - 1) / 2 * M2²)^(1 / (γ - 1)), SA[0.0, 0.0], p02 * p∞)
    init(m) = m[1] <= Csh[1] && m[2] < 0.55 && m[1] > -0.15 + m[2]^2 / 2.8 ? stag :
              m[1] > Csh[1] && m[2] < 0.5 ? conserved(1.0, SA[0.0, 0.0], p∞) : U∞
    u = reduce(vcat, [init(sum(x[c]) / 3) for c in cells])

    local U, info, q, good
    failed = ""
    rows, vals = String[], Vector{Float64}[]
    hdr = @sprintf("%5s %8s %8s %9s %9s %9s %8s %8s %8s %9s %s", "level", "cells", "res drop", "Δ/D", "p_st/p∞",
                   "p_st err", "ρ2", "p2", "H rms", "CD_fore", join((@sprintf("p(%.1f)", s) for s in STATIONS), " "))
    say(hdr)
    for (lev, N) in enumerate(LEVELS)
        hmin = HMIN0 * sqrt(LEVELS[end] / N)
        ncyc = lev == 1 ? 7 : 3
        for cyc in 1:ncyc
            # the last solve of each level is converged further: its values enter the table
            isfirst, isend, islast = lev == 1 && cyc == 1, cyc == ncyc, lev == length(LEVELS) && cyc == ncyc
            tol = islast ? 1e-10 : isend ? 1e-9 : 1e-6
            U, info = steady!(u, d; maxit = isfirst ? 300 : isend ? 200 : 80, tol, cfl0 = isfirst ? 0.5 : 20.0,
                              cflmax = isfirst ? 1e3 : isend ? 1e8 : 1e5, say)
            # a level counts only if its last solve converged (residual down by 1e-7 at least) with the floors
            # inactive; else one retry with a slow CFL ramp, and if that fails too, the previous level is the result
            converged(i) = i.rf <= 1e-7 * i.r0 && i.nfloor == 0
            if isend && !converged(info)
                say("   level $lev: last solve not converged, retry with a slow CFL ramp")
                U, info = steady!(copy(U.u), d; maxit = 300, tol, cfl0 = 1.0, growth = 1.2, cflmax = 1e8,
                                  rref = info.r0, say)
                if !converged(info)
                    failed = "level $lev failed to converge" * (lev > 1 ? "; the result is level $(lev - 1)" : "")
                    say("   ", failed)
                    break
                end
            end
            u = copy(U.u)
            sl, q = stagnationline(U, hmin), forebodyquantities(x, bf, u)
            say(@sprintf("level %d cycle %d  cells %6d  Δ/D %.5f  p_st/p∞ %.3f  CD_fore %.5f  t = %.0f s",
                         lev, cyc, length(cells), sl.Δ, q.pstag, q.cd, time() - t0))
            if cyc == ncyc
                h = enthalpy(x, cells, u)
                push!(vals, [sl.Δ, q.pstag, sl.ρ2, sl.p2, h.rmssmooth, q.cd, q.st...])
                push!(rows, @sprintf("%5d %8d %8.1e %9.5f %9.3f %8.3f%% %8.4f %8.3f %8.1e %9.5f %s", lev, length(cells),
                                     info.rf / info.r0, sl.Δ, q.pstag, 100 * (q.pstag / p02 - 1), sl.ρ2, sl.p2,
                                     h.rmssmooth, q.cd, join((@sprintf("%7.3f", s) for s in q.st), " ")))
                say(rows[end])
                writeoutput(joinpath(OUT, "level_$lev"), mesh, x, cells, u)
                good = (; mesh, x, cells, bf, d, U, info, u = copy(u), hmin, lev)
                lev == length(LEVELS) && break
            end
            M, Ñ = metrictarget(x, cells, u[1:4:end]; N, hmin, s = sqrt(2e4 / N))
            Ml = limit_metric(M, implied_metric(x, cells); href = 2)
            ad = adapt(x, cells, Ml; bf.facets, facet_tags = bf.tags)
            mesh2 = Mesh(ad.x, ad.cells; colors = nothing)
            cent = [sum(mesh2.x[c]) / 3 for c in mesh2.cells]
            u = reduce(vcat, evaluate(FEFunction(d.X, u), cent))
            mesh, x, cells = mesh2, mesh2.x, mesh2.cells
            bf = boundaryfacets(x, cells)
            d = discretization(mesh)
        end
        isempty(failed) || break
    end
    tsolve = time() - t0
    @isdefined(good) || error(failed)
    (; mesh, x, cells, bf, d, U, info, u) = good
    q = forebodyquantities(x, bf, u)

    # checks on the final solution
    open(joinpath(OUT, "levels.txt"), "w") do io
        println(io, hdr); foreach(r -> println(io, r), rows)
    end
    open(joinpath(OUT, "checks.txt"), "w") do c
        say2(a...) = (println(stdout, a...); println(c, a...); println(log, a...))
        sl = stagnationline(U, good.hmin)
        say2(@sprintf("Orion-like capsule, M = %.1f, γ = %.1f, inviscid, axisymmetric; lengths in the maximum \
                      diameter D", Ma, γ))
        say2("final mesh: ", length(cells), " cells, ", length(x), " vertices; SimplexAdapt.check: ",
             SimplexAdapt.check(x, cells; facets = bf.facets, facet_tags = bf.tags), "; level ", good.lev)
        isempty(failed) || say2("NOTE: ", failed)
        say2("1. freestream preservation: max relative residual ", freestream)
        say2(@sprintf("2. stagnation line: shock at x = %.5f (density crossing (1 + ρ2)/2), standoff Δ/D = %.5f, \
                      Δ/Rn = %.5f",
                      -sl.Δ, sl.Δ, sl.Δ / Rn))
        say2(@sprintf("   behind the shock (line through 4 to 16 smallest sizes behind it, extrapolated to it): \
                      ρ2/ρ1 = %.4f (RH %.4f, error %.2f%%), p2/p1 = %.3f (RH %.3f, error %.2f%%)",
                      sl.ρ2, ρ2RH, 100 * (sl.ρ2 / ρ2RH - 1), sl.p2, p2RH, 100 * (sl.p2 / p2RH - 1)))
        say2(@sprintf("   (quadratic through the whole layer, extrapolated to the shock: ρ2/ρ1 = %.4f, error %.2f%%, \
                      p2/p1 = %.3f, error %.2f%%)", sl.ρ2fit, 100 * (sl.ρ2fit / ρ2RH - 1), sl.p2fit,
                      100 * (sl.p2fit / p2RH - 1)))
        say2(@sprintf("   stagnation pressure: wall facet at the axis %.3f p∞, fit extrapolated to the wall %.3f p∞; \
                      Rayleigh pitot %.3f p∞; errors %.3f%%, %.3f%%", q.pstag, sl.pstagfit, p02,
                      100 * (q.pstag / p02 - 1), 100 * (sl.pstagfit / p02 - 1)))
        h = enthalpy(x, cells, u)
        say2(@sprintf("3. total enthalpy H/H∞ - 1 in the forebody shock layer (x ≤ %.4f, ρ > 1.01, %d cells): \
                      max %.2e, RMS %.2e; without the cells in the shock (vertex densities vary > 5%%, %d cells left): \
                      max %.2e, RMS %.2e", Csh[1], h.nlayer, h.maxall, h.rmsall, h.nsmooth, h.maxsmooth, h.rmssmooth))
        say2("4. convergence over the levels (end of each level; res drop of its last solve; H rms as in 3. without \
              the shock; p(s) wall pressure / p∞ at r = s D/2):")
        say2(hdr); foreach(say2, rows)
        if length(vals) >= 2
            a, b = vals[end-1], vals[end]
            # first order: f = f∞ + C h with h ∝ N^(-1/2), so f∞ ≈ (√2 f_N - f_(N/2)) / (√2 - 1)
            ex = (√2 * b - a) / (√2 - 1)
            names = ["Δ/D", "p_st/p∞", "ρ2", "p2", "H rms", "CD_fore", (@sprintf("p(%.1f)", s) for s in STATIONS)...]
            say2("   change from the second last to the last level, and first-order extrapolation from both:")
            for i in eachindex(names)
                say2(@sprintf("     %-8s %+8.3f%%   extrapolated %.5g", names[i], 100 * (b[i] / a[i] - 1), ex[i]))
            end
            say2(@sprintf("   extrapolated errors: p_st %.3f%% (Rayleigh), ρ2 %.3f%%, p2 %.3f%% (Rankine-Hugoniot)",
                          100 * (ex[2] / p02 - 1), 100 * (ex[3] / ρ2RH - 1), 100 * (ex[4] / p2RH - 1)))
        end
        say2(@sprintf("   reference: Kaattari's method (NASA TN D-4539, 1968) for this body (Rb/rm = 2.4, rc/rm = 0.1) \
                      at M = 10, γ = 1.4: Δ/D ≈ 0.143 (0.134–0.153 for the readings of its charts); \
                      computed %.4f, %.1f%% off", sl.Δ, 100 * (sl.Δ / 0.143 - 1)))
        say2(@sprintf("5. final solve: %d iterations, residual %.2e → %.2e (drop %.1e); cells at the floors: %d",
                      info.iters, info.r0, info.rf, info.rf / info.r0, info.nfloor))
        # the wake and the boundaries
        ρ = u[1:4:end]
        P = [pressure(view4(u, k)) for k in eachindex(cells)]
        cen = [sum(x[c]) / 3 for c in cells]
        Mach = [norm(SA[u[4k-2], u[4k-1]]) / ρ[k] / sqrt(γ * P[k] / ρ[k]) for k in eachindex(cells)]
        wall = wallpressure(x, bf, u)
        cone = filter(f -> f.tag == 20 || (1000 <= f.tag < 2000 && f.m[1] > Csh[1]), wall)
        conecells = [bf.cell[k] for k in eachindex(bf.tags) if bf.tags[k] == 20]
        say2(@sprintf("   Mach number in the wall cells of the backshell cone: min %.2f (the flow leaving the forebody \
                      is supersonic)", minimum(Mach[conecells])))
        emin = argmin(ρ)
        say2(@sprintf("   density min %.3e at (%.3f, %.3f), pressure min %.3e p∞; floors %.0e (ρ), %.0e (p/p∞)",
                      ρ[emin], cen[emin]..., minimum(P) / p∞, ρfloor, pfloor / p∞))
        top = [k for k in eachindex(cells) if cen[k][2] > Rtop - 0.1]
        say2(@sprintf("   largest |ρ - 1| in the cells within 0.1 of the top boundary: %.2e (the shock leaves through \
                      the outflow)", maximum(k -> abs(ρ[k] - 1), top)))
        st = [stretch(x, c) for c in cells]
        say2(@sprintf("   element stretch (longest edge / height): max %.1f, 99%% %.1f, 90%% %.1f, median %.1f",
                      maximum(st), quantile(st, 0.99), quantile(st, 0.9), quantile(st, 0.5)))
        say2(@sprintf("   time: %.0f s for all levels", tsolve))
        open(joinpath(OUT, "stagnation_line.txt"), "w") do io
            println(io, "# x  rho  p/pinf  (r = 0+, final mesh)")
            for k in eachindex(sl.xs); @printf(io, "%.6f %.6f %.6f\n", sl.xs[k], sl.ρs[k], sl.ps[k]); end
        end
        open(joinpath(OUT, "surface.txt"), "w") do io
            println(io, "# forebody wall facets of the final mesh: x r p/pinf p/p02(Rayleigh)")
            for f in sort(q.fb; by = f -> f.m[2])
                @printf(io, "%.6f %.6f %.5f %.6f\n", f.m..., f.p / p∞, f.p / p∞ / p02)
            end
        end
    end
    writeoutput(joinpath(OUT, "final"), mesh, x, cells, u)
    say(@sprintf("total time %.0f s", time() - t0))
    close(log)
end

# density, pressure (/p∞) and Mach number per cell and averaged to the vertices, for smooth rendering
function writeoutput(file, mesh, x, cells, u)
    ρ = u[1:4:end]
    p = [pressure(SVector{4}(view(u, 4k-3:4k))) / p∞ for k in eachindex(cells)]
    M = [norm(SA[u[4k-2], u[4k-1]]) / ρ[k] / sqrt(p[k] * p∞ * γ / ρ[k]) for k in eachindex(cells)]
    Q0, Q1 = Field(mesh, P0), Field(mesh, P1)
    v(f) = FEFunction(Q1, first(vertexaverage(x, cells, f)))
    writevtk(file, mesh; density = v(ρ), pressure = v(p), mach = v(M), density_cell = FEFunction(Q0, ρ),
             pressure_cell = FEFunction(Q0, p), mach_cell = FEFunction(Q0, M))
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()

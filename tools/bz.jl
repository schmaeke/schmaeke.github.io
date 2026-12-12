# Scroll waves of the Belousov–Zhabotinsky (BZ) reaction in a 3D vessel: an expanding scroll ring in a cube of gel,
# computed with P1 elements in MicroFE.jl. It makes a header tile of schmaeke.dev; the wavefronts are rendered as
# isosurfaces of u in ParaView.
#
#     cd tools && julia --project=. -t 8 bz.jl              (parts: … bz.jl nagumo spiral scroll; coarse test: … quick)
#
# Model. The two-variable Oregonator (Tyson & Fife 1980) of the photosensitive, Ru-catalysed BZ reaction (with the
# photo-induced bromide flux φ, Krug, Pohlmann & Kuhnert 1990), the catalyst immobilised in a gel (Dv = 0):
#     ∂u/∂t = Du Δu + (u - u² - (f v + φ)(u - q)/(u + q))/ε,    ∂v/∂t = Dv Δv + u - v,    ∇u ⋅ n = ∇v ⋅ n = 0,
# u ~ HBrO₂, v ~ oxidised catalyst, dimensionless. ε = 0.1, f = 2, q = 0.002, φ = 0.01, Du = 1, Dv = 0: an excitable
# medium (stable rest state u = v ≈ 0.0029) with rigidly rotating spirals, as used by Li, Cai, Zhang, Panfilov &
# Dierckx, J. Chem. Phys. 140, 184901 (2014) (arXiv:1403.1116), who report the free-spiral period T₀ = 7.382. The core
# is large (tip circle of radius 3.8) and the waves are long (λ ≈ 29, i.e. the arms are involutes of a circle of
# radius λ/2π). The more excitable set of Jahnke & Winfree (ε = 0.01, f = 1.4, Dv = 0.6; T = 1.55, λ = 10.5 in
# Sutthiopad et al., Phys. Rev. E 91, 052912, 2015) has an oscillatory rest state and fronts ten times steeper, about
# 30× the cost in 3D; it was not used.
#
# Geometry and the 3D state. The cube [0, 48]³ (no flux), about 1.6 wavelengths across. Initial condition: a flat disc
# of excitation (radius Rf + 3 = 11, 1.5 thick) above a refractory disc (6 thick), i.e. the 2D broken wave below rotated
# about the vertical axis. The disc travels up, its rim curls into a scroll ring: a ring-shaped filament (the line
# where u = 0.2 meets v = 0.08) at mid-height, around which the waves rotate, emitting nested shells upwards and
# outwards. In this weakly excitable medium the filament tension is negative: the ring expands (period-averaged radius
# from 8.1 at t = 8.5 to 12.1 at t = 31, d(R²)/dt ≈ 4) and stays round (all tip points within 0.2 of a circle), while
# rising slowly (0.05 per unit time). Negative tension at low excitability of the Oregonator is known (Alonso, Sagués &
# Mikhailov, J. Phys. Chem. A 110, 12063, 2006); its value for these parameters is not published. Later times, when
# the ring reaches the walls, were not computed.
#
# Discretization. P1 on Kuhn tetrahedra of the uniform grid h, lumped mass. Strang splitting per step Δt: the reaction
# over Δt/2 at every vertex (two-stage, L-stable SDIRK of order 2 with substeps ≤ ε/4; the u-equation is stiff, up to
# |∂/∂u| ~ 10³, so it is implicit, solved per vertex by safeguarded Newton), diffusion over Δt by Crank–Nicolson with
# the constant SPD matrix M/Δt + Du K/2, solved by Jacobi-preconditioned CG (about 10 iterations; the factor of a
# sparse Cholesky decomposition would cost more per solve in 3D), the reaction over Δt/2 again. Second order in h and
# Δt.
# Tile resolution h = 0.3 (front width √(ε Du) = 0.32), Δt = 0.02.
#
# Checks, written to checks.txt: (1) the planar front of the Nagumo equation u_t = Δu + u(1 - u)(u - a)/ε with the same
# scheme, ε = 0.1, a = 0.25, exact speed √(1/2ε)(1 - 2a): convergence of the speed in h and Δt; CG against Cholesky.
# (2) 2D spirals on [0, 50]²: period T, wavelength λ and core radius in h and Δt, extrapolation, the tile's errors.
# (3) T against Li et al. (4) In every run: |change of ∫u| in the diffusion steps (no-flux boundaries; it vanishes up
# to the CG tolerance), the ranges of u and v (positivity, boundedness). 3D: the ring radius, height, drift and tension
# coefficient at h = 0.4 and h = 0.3, and the period of the 3D waves.
#
# Output in tools/output/bz/: bz_1.vti, bz_2.vti, bz_3.vti (u and v at the grid vertices, the same nodal values as the
# P1 fields, as VTK image data) at t = 31 - Tp/3, 31 - Tp/6 and 31 (Tp the period); bz_2.vtu (the tetrahedral mesh
# with u and v, for the middle snapshot); bz_filament_<k>.vtu (the filament as line segments); spiral2d.vtu (a 2D
# spiral, h = 0.1); checks.txt. Run time: 27 minutes on 8 threads, peak memory 9 GB (on helios); the 3D run at the
# tile resolution alone 12.5 minutes.
using MicroFE, StaticArrays, LinearAlgebra, SparseArrays, Printf, WriteVTK

const out = mkpath(joinpath(@__DIR__, "output", "bz"))
const parts = isempty(ARGS) ? ["nagumo", "spiral", "scroll"] : ARGS

const t0 = time()
const report = IOBuffer()                                       # everything said goes to checks.txt, too
say(s...) = (println(s...); println(report, s...); flush(stdout))
sprintf(f, args...) = Printf.format(Printf.Format(f), args...)

# ---------------------------------------------------------------------------------------------------------------------
# Kinetics. Both models have a fast, stiff variable u and a slow variable v with linear kinetics v' = α u - β v; only
# the rate of u and its partial derivatives differ.
struct Oregonator
    ε::Float64
    f::Float64
    q::Float64
    φ::Float64
end
rate(k::Oregonator, u, v) = (u - u^2 - (k.f * v + k.φ) * (u - k.q) / (u + k.q)) / k.ε
drate(k::Oregonator, u, v) = ((1 - 2u - 2k.q * (k.f * v + k.φ) / (u + k.q)^2) / k.ε, -k.f * (u - k.q) / (u + k.q) / k.ε)
vcoef(::Oregonator) = (1.0, 1.0)
bracket(k::Oregonator) = (-0.999k.q, 2.0)                       # the rate is +∞ at u = -q

struct Nagumo                                                   # u' = u (1 - u)(u - a) / ε, no v
    ε::Float64
    a::Float64
end
rate(k::Nagumo, u, v) = u * (1 - u) * (u - k.a) / k.ε
drate(k::Nagumo, u, v) = ((-3u^2 + 2(1 + k.a) * u - k.a) / k.ε, 0.0)
vcoef(::Nagumo) = (0.0, 0.0)
bracket(::Nagumo) = (-1.0, 2.0)

# One implicit stage y = b + g F(y) at a node: v is linear in u, v = (b_v + g α u) / (1 + g β), which leaves a scalar
# equation G(u) = u - b_u - g rate(u, v(u)) = 0 for u, increasing in u for g ≤ ε/4 (|∂rate/∂u| ≤ 1/ε where it is
# positive). Newton's method safeguarded by bisection on a bracket of the root.
function stage(k, bu, bv, g)
    α, β = vcoef(k)
    s = g / (1 + g * β)
    vof(u) = (bv + g * α * u) / (1 + g * β)
    lo, hi = bracket(k)
    u = clamp(bu, lo, hi)
    for _ in 1:60
        v = vof(u)
        G = u - bu - g * rate(k, u, v)
        abs(G) < 1e-14 * (1 + abs(bu)) && break
        G < 0 ? (lo = u) : (hi = u)
        ru, rv = drate(k, u, v)
        un = u - G / (1 - g * (ru + rv * α * s))
        u = lo < un < hi ? un : (lo + hi) / 2
    end
    u, vof(u)
end

# The reaction over a time τ at one node: nsub steps of the two-stage, L-stable SDIRK method of order 2 (Alexander
# 1977), γ = 1 - 1/√2: Y₁ = y + γδ F(Y₁), y⁺ = Y₂ = y + (1 - γ)δ F(Y₁) + γδ F(Y₂).
const γ = 1 - 1 / sqrt(2)
function react(k, u, v, τ, nsub)
    δ = τ / nsub
    for _ in 1:nsub
        u1, v1 = stage(k, u, v, γ * δ)
        c = (1 - γ) / γ                                         # (1 - γ)δ F(Y₁) = c (Y₁ - y)
        u, v = stage(k, u + c * (u1 - u), v + c * (v1 - v), γ * δ)
    end
    u, v
end
function react!(k, u, v, τ, nsub)
    Threads.@threads for i in eachindex(u)
        @inbounds u[i], v[i] = react(k, u[i], v[i], τ, nsub)
    end
end

# ---------------------------------------------------------------------------------------------------------------------
# Diffusion over Δt by Crank–Nicolson with the lumped mass m: (M/Δt + D K/2) u⁺ = (M/Δt - D K/2) u, with the constant
# SPD matrix A = M/Δt + D K/2. Its condition number is about 1 + Δt D λ_max(M⁻¹K)/2 (≈ 2–5 here), so Jacobi-
# preconditioned conjugate gradients, warm-started from u, reach a relative residual of 1e-10 in about 10 iterations:
# cheaper than the triangular solves with a sparse Cholesky factor, whose fill grows like n^(4/3) in 3D. The matrix is
# symmetric, so the product runs column-wise in parallel (column j of A is row j).
function symmul!(y, A, x)
    rv, nz, cp = rowvals(A), nonzeros(A), A.colptr
    Threads.@threads for j in 1:size(A, 2)
        s = 0.0
        @inbounds for k in cp[j]:(cp[j + 1] - 1)
            s += nz[k] * x[rv[k]]
        end
        @inbounds y[j] = s
    end
    y
end
# threaded reductions and updates over chunks of the index range
const nchunk = 64
chunks(n) = (((c - 1) * n ÷ nchunk + 1):(c * n ÷ nchunk) for c in 1:nchunk)
function tsum(f, n)
    part = zeros(nchunk)
    Threads.@threads for c in 1:nchunk
        s = 0.0
        @inbounds for i in ((c - 1) * n ÷ nchunk + 1):(c * n ÷ nchunk)
            s += f(i)
        end
        part[c] = s
    end
    sum(part)
end

struct Diffusion
    A::SparseMatrixCSC{Float64,Int}
    K::SparseMatrixCSC{Float64,Int}                             # D K/2
    mΔ::Vector{Float64}                                         # m/Δt
    d::Vector{Float64}                                          # diagonal of A
    r::Vector{Float64}
    p::Vector{Float64}
    Ap::Vector{Float64}
    iters::Base.RefValue{Int}
    F::Any                                                      # a Cholesky factor of A instead of CG, for checks
end
function Diffusion(K, m, D, Δt; direct = false)
    Kh = (D / 2) * K
    A = Kh + spdiagm(m ./ Δt)
    n = length(m)
    Diffusion(A, Kh, m ./ Δt, Vector(diag(A)), zeros(n), zeros(n), zeros(n), Ref(0), direct ? cholesky(A) : nothing)
end
function diffuse!(S::Diffusion, u; tol = 1e-10)
    A, d, r, p, Ap, b = S.A, S.d, S.r, S.p, S.Ap, S.r
    n = length(u)
    symmul!(Ap, S.K, u)
    Threads.@threads for i in 1:n                               # b = (M/Δt - D K/2) u, then r = b - A u (u as start)
        @inbounds b[i] = S.mΔ[i] * u[i] - Ap[i]
    end
    S.F === nothing || return (u .= S.F \ b)
    nb = sqrt(tsum(i -> b[i]^2, n))
    symmul!(Ap, A, u)
    Threads.@threads for i in 1:n
        @inbounds r[i] -= Ap[i]
        @inbounds p[i] = r[i] / d[i]
    end
    rz = tsum(i -> r[i]^2 / d[i], n)
    for it in 1:1000
        rr = tsum(i -> r[i]^2, n)
        if sqrt(rr) <= tol * nb
            S.iters[] += it - 1
            return u
        end
        symmul!(Ap, A, p)
        α = rz / tsum(i -> p[i] * Ap[i], n)
        Threads.@threads for i in 1:n
            @inbounds u[i] += α * p[i]
            @inbounds r[i] -= α * Ap[i]
        end
        rzn = tsum(i -> r[i]^2 / d[i], n)
        β = rzn / rz
        rz = rzn
        Threads.@threads for i in 1:n
            @inbounds p[i] = r[i] / d[i] + β * p[i]
        end
    end
    error("CG did not converge")
end

# The scheme: Strang splitting, reaction Δt/2, diffusion Δt, reaction Δt/2 (second order in Δt; the reaction steps
# take nsub SDIRK substeps of at most ε/4).
struct Scheme{Kin}
    k::Kin
    Su::Diffusion
    Sv::Union{Nothing,Diffusion}
    Δt::Float64
    nsub::Int
end
function Scheme(k, mesh, Du, Dv, Δt; direct = false)
    X = Field(mesh, P1)
    m = assemble((v, _) -> v, X)                                # lumped mass: row sums of the P1 mass matrix
    K = assemble((u, v, _) -> ∇(u) ⋅ ∇(v), X, X)
    Scheme(k, Diffusion(K, m, Du, Δt; direct), Dv > 0 ? Diffusion(K, m, Dv, Δt; direct) : nothing, Δt,
           max(1, ceil(Int, Δt / 2 / (k.ε / 4))))
end
mass(S::Scheme) = S.Su.mΔ .* S.Δt
function step!(S::Scheme, u, v; balance = nothing)
    react!(S.k, u, v, S.Δt / 2, S.nsub)
    if balance !== nothing                                      # the boundary flux of the diffusion step: m ⋅ u kept
        m = mass(S)
        before = dot(m, u)
        diffuse!(S.Su, u)
        balance[] = max(balance[], abs(dot(m, u) - before) / abs(before))
    else
        diffuse!(S.Su, u)
    end
    S.Sv === nothing || diffuse!(S.Sv, v)
    react!(S.k, u, v, S.Δt / 2, S.nsub)
end

# ---------------------------------------------------------------------------------------------------------------------
# Tips and filaments: the points where u = u★ and v = v★ (Jahnke, Skaggs, Winfree 1989). On a triangle with linear u,
# v, solve for the barycentric coordinates; keep the point if it lies in the triangle.
function crossing(xs, us, vs, u★, v★)
    M = SA[1.0 1.0 1.0; us[1] us[2] us[3]; vs[1] vs[2] vs[3]]
    abs(det(M)) < 1e-300 && return nothing
    λ = M \ SA[1.0, u★, v★]
    all(>=(-1e-12), λ) || return nothing
    λ[1] * xs[1] + λ[2] * xs[2] + λ[3] * xs[3]
end
straddles(vals, c) = minimum(vals) <= c <= maximum(vals)
function tips(mesh::Mesh{2}, u, v, u★, v★)
    pts = SVector{2,Float64}[]
    for c in mesh.cells
        us, vs = u[c], v[c]
        (straddles(us, u★) && straddles(vs, v★)) || continue
        p = crossing(mesh.x[c], us, vs, u★, v★)
        p === nothing || push!(pts, p)
    end
    pts
end
# In a tetrahedron the two level sets meet in a segment, whose ends lie on two of the faces.
const faces = (SA[1, 2, 3], SA[1, 2, 4], SA[1, 3, 4], SA[2, 3, 4])
function filament(mesh::Mesh{3}, u, v, u★, v★)
    segs = Tuple{SVector{3,Float64},SVector{3,Float64}}[]
    for c in mesh.cells
        us, vs = u[c], v[c]
        (straddles(us, u★) && straddles(vs, v★)) || continue
        ends = SVector{3,Float64}[]
        for f in faces
            p = crossing(mesh.x[c[f]], us[f], vs[f], u★, v★)
            p === nothing || push!(ends, p)
        end
        length(ends) >= 2 && push!(segs, (ends[1], ends[2]))
    end
    segs
end

# upward crossings of u★ in time at probe vertices, interpolated linearly between steps
struct Probes
    ids::Vector{Int}
    last::Vector{Float64}
    times::Vector{Vector{Float64}}
end
Probes(ids, u) = Probes(ids, u[ids], [Float64[] for _ in ids])
function record!(P::Probes, u, t, Δt, u★)
    for (j, i) in enumerate(P.ids)
        a, b = P.last[j], u[i]
        a < u★ <= b && push!(P.times[j], t - Δt + Δt * (u★ - a) / (b - a))
        P.last[j] = b
    end
end
nearest(mesh, p) = argmin(i -> sum(abs2, mesh.x[i] - p), eachindex(mesh.x))


# least-squares fit of c + C hᵖ to (h, c) data: the exponent p by a scan, then c and C linear
function richardson(hs, cs)
    best = (Inf, 0.0, 0.0, 0.0)
    for p in 0.5:0.01:4
        A = [ones(length(hs)) hs .^ p]
        c, C = A \ cs
        r = sum(abs2, A * [c, C] - cs)
        r < best[1] && (best = (r, p, c, C))
    end
    best[2], best[3]                                            # rate, extrapolated value
end
order(e1, e2, h1, h2) = log(abs(e1 / e2)) / log(h1 / h2)

# ---------------------------------------------------------------------------------------------------------------------
# Parameters. The two-variable Oregonator of the photosensitive BZ reaction with the catalyst immobilized in a gel
# (Dv = 0), in the excitable regime with a rigidly rotating spiral: ε = 0.1, f = 2, q = 0.002, φ = 0.01, as in Li,
# Cai, Zhang, Panfilov, Dierckx, J. Chem. Phys. 140, 184901 (2014), who give the free spiral period T₀ = 7.382.
const bz = Oregonator(0.1, 2.0, 0.002, 0.01)
const Du, Dv = 1.0, 0.0
const u★, v★ = 0.2, 0.08                                        # tip and filament: u = u★ meets v = v★

# A broken plane wave travelling in +x: an excited band ahead of a refractory band, both only for y > yc. Its free end
# curls into a spiral; the centre of rotation settles about 4.5 behind and 3 above (xc, yc).
function brokenwave(x, xc, yc; band = 1.5, refr = 6.0, vref = 0.3)
    x[2] < yc && return (0.0, 0.0)
    xc - band < x[1] < xc && return (0.8, 0.0)
    xc - band - refr < x[1] <= xc - band && return (0.0, vref)
    (0.0, 0.0)
end

# ---------------------------------------------------------------------------------------------------------------------
# 1. Code check: a planar front of the bistable Nagumo equation u_t = D Δu + u (1 - u)(u - a)/ε, with the same scheme
# and the same stiffness (ε = 0.1, D = 1, a = 0.25), on 3D Kuhn meshes of the box [0, 30] × [0, 2h]²: the front
# U(x - ct) = 1/(1 + exp((x - ct)/w)), w = √(2Dε), travels at c = √(D/2ε)(1 - 2a) exactly. Its position is
# X(t) = ∫u dV / A (A the cross-section), the speed the least-squares slope of X over t ∈ [2, 10].
const nag = Nagumo(0.1, 0.25)
const cnag = sqrt(Du / 2nag.ε) * (1 - 2nag.a)
function nagumo(h, Δt; direct = false)
    Lx, x0, T = 30.0, 6.0, 10.0
    mesh = cubemesh(range(0, Lx, round(Int, Lx / h) + 1), range(0, 2h, 3), range(0, 2h, 3))
    S = Scheme(nag, mesh, Du, 0.0, Δt; direct)
    u = [1 / (1 + exp((x[1] - x0) / sqrt(2Du * nag.ε))) for x in mesh.x]
    v = zeros(length(u))
    m, ts, Xs = mass(S), Float64[], Float64[]
    for s in 1:round(Int, T / Δt)
        step!(S, u, v)
        s * Δt >= 2 - 1e-9 && (push!(ts, s * Δt); push!(Xs, dot(m, u) / 4h^2))
    end
    ([ones(length(ts)) ts] \ Xs)[2]
end

function part_nagumo()
    say("\n== 1. Code check: planar Nagumo front, exact speed c = √(D/2ε)(1 - 2a) = ", sprintf("%.6f", cnag))
    say("Strang splitting (SDIRK2 reaction, Crank–Nicolson diffusion, lumped mass), 3D Kuhn meshes")
    say("(a) in h at Δt = 0.0025 (time error below 1e-5 by (b)):")
    hs = [0.4, 0.2, 0.1, 0.05]
    cs = [nagumo(h, 0.0025) for h in hs]
    for (i, h) in enumerate(hs)
        e = cs[i] - cnag
        say(sprintf("  h = %.3f (h/w = %.2f): c = %.6f, error %+.2e (%+.3f %%)%s", h, h / sqrt(2Du * nag.ε), cs[i], e,
                    100e / cnag, i > 1 ? sprintf(", rate %.2f", order(cs[i - 1] - cnag, e, hs[i - 1], h)) : ""))
    end
    say("(b) in Δt at h = 0.1, against Δt = 0.00125 on the same mesh (the time error alone) and against the exact c:")
    ref = nagumo(0.1, 0.00125)
    Δts = [0.16, 0.08, 0.04, 0.02, 0.01]
    cs = [nagumo(0.1, Δt) for Δt in Δts]
    for (i, Δt) in enumerate(Δts)
        say(sprintf("  Δt = %.3f: c = %.6f, time error %+.2e%s, total error %+.3f %%", Δt, cs[i], cs[i] - ref,
                    i > 1 ? sprintf(" (rate %.2f)", order(cs[i - 1] - ref, cs[i] - ref, Δts[i - 1], Δt)) : "",
                    100(cs[i] - cnag) / cnag))
    end
    say(sprintf("(c) linear solver: CG (rel. residual 1e-10) against a sparse Cholesky factor, h = 0.1, Δt = 0.04: " *
                "speeds differ by %.1e", abs(nagumo(0.1, 0.04) - nagumo(0.1, 0.04; direct = true))))
end

# ---------------------------------------------------------------------------------------------------------------------
# 2. The 2D spiral on [0, L]² (no flux), started from a broken wave placed so that it rotates about the centre. The
# period: upward crossings of u★ at 8 probes, mean of the last 3 periods; the tip (u = u★, v = v★) every 0.05;
# rotation centre and core radius from the tip path over the last period; the wavelength λ = v_r T from the radial
# speed v_r of the arms between 12 and 22 from the centre (arrival times at 11 probes on each of 8 rays). The arms are
# involutes of a circle of radius λ/2π, so there the spacing along a ray exceeds λ by 1–4 %; λ is the far-field value.
function spiral(h, Δt; L = 50.0, T = 50.0, file = nothing)
    tw = time()
    n = round(Int, L / h)
    mesh = cubemesh(range(0, L, n + 1), range(0, L, n + 1))
    S = Scheme(bz, mesh, Du, Dv, Δt)
    uv = [brokenwave(x, L / 2 + 4.5, L / 2 - 3) for x in mesh.x]
    u, v = first.(uv), last.(uv)
    P = Probes([nearest(mesh, SA[L / 2 + 0.4L * cos(a), L / 2 + 0.4L * sin(a)]) for a in (0:7) .* π / 4], u)
    rays, radii0 = (0:7) .* π / 4 .+ π / 8, 12:1.0:22
    R = Probes([nearest(mesh, SA[L / 2 + r * cos(a), L / 2 + r * sin(a)]) for a in rays for r in radii0], u)
    tt, tp = Float64[], SVector{2,Float64}[]
    every = max(1, round(Int, 0.05 / Δt))
    bal, umin, umax, vmin, vmax = Ref(0.0), Inf, -Inf, Inf, -Inf
    steps = round(Int, T / Δt)
    for s in 1:steps
        step!(S, u, v; balance = bal)
        record!(P, u, s * Δt, Δt, u★)
        record!(R, u, s * Δt, Δt, u★)
        if s % every == 0
            (a, b), (c, d) = extrema(u), extrema(v)
            umin, umax, vmin, vmax = min(umin, a), max(umax, b), min(vmin, c), max(vmax, d)
            if s * Δt > T / 2
                pts = tips(mesh, u, v, u★, v★)
                length(pts) == 1 && (push!(tt, s * Δt); push!(tp, pts[1]))
            end
        end
    end
    per = mean(reduce(vcat, [diff(ts)[(end - 2):end] for ts in P.times]))
    spread = maximum(abs(d - per) for ts in P.times for d in diff(ts)[(end - 2):end])
    last1 = tt .> T - per
    last2 = T - 2per .< tt .<= T - per
    centre = sum(tp[last1]) / count(last1)
    radii = [norm(p - centre) for p in tp[last1]]
    drift = norm(centre - sum(tp[last2]) / count(last2))
    rcore = mean(radii)
    uh = FEFunction(Field(mesh, P1), u)
    # arrival times of one arm at the ray probes: the latest crossing at the innermost probe that leaves a period to
    # reach the outer ones, then the first crossing after it at each probe; radial speed by least squares
    λs = map(eachindex(rays)) do j
        ids = (j - 1) * length(radii0) .+ (1:length(radii0))
        t1 = filter(<(T - per), R.times[ids[1]])[end]
        ts = [first(filter(>=(t1 - 1e-9), R.times[i])) for i in ids]
        rs = [norm(mesh.x[R.ids[i]] - centre) for i in ids]
        ([ones(length(ts)) ts] \ rs)[2] * per
    end
    λ = mean(λs)
    file === nothing || writevtk(file, mesh; u = uh, v = FEFunction(Field(mesh, P1), v))
    (; T = per, spread, λ, λspread = maximum(abs, λs .- λ), centre = centre .- L / 2, rcore,
     rigid = (maximum(radii) - minimum(radii)) / rcore, drift, umin, umax, vmin, vmax, bal = bal[],
     cg = S.Su.iters[] / steps, nv = length(u), time = time() - tw)
end
mean(x) = sum(x) / length(x)

function sayspiral(h, Δt, r)
    say(sprintf("  h = %.3f, Δt = %.4f (%d vertices): T = %.4f (±%.0e), λ = %.3f (8 rays ±%.3f), core radius %.3f " *
                "(tip radius varies %.1e: rigid; centre (%.2f, %.2f) from the box centre, drift per period %.1e), " *
                "u ∈ [%.4f, %.4f], v ∈ [%.4f, %.4f], |Δ ∫u| in the diffusion steps %.0e, CG %.1f/step, %.0f s", h, Δt,
                r.nv, r.T, r.spread, r.λ, r.λspread, r.rcore, r.rigid, r.centre..., r.drift, r.umin, r.umax, r.vmin,
                r.vmax, r.bal, r.cg, r.time))
end

function part_spiral(htile, Δttile)
    say("\n== 2. 2D spiral: convergence of period T and wavelength λ (domain [0, 50]², t ≤ 50, about 7 periods)")
    say("(a) in h at Δt = 0.02:")
    hs = [0.4, 0.3, 0.2, 0.1, 0.05]
    rh = [spiral(h, 0.02; file = h == 0.1 ? joinpath(out, "spiral2d") : nothing) for h in hs]
    foreach(i -> sayspiral(hs[i], 0.02, rh[i]), eachindex(hs))
    pT, Th = richardson(hs[3:end], [r.T for r in rh[3:end]])
    pλ, λh = richardson(hs[3:end], [r.λ for r in rh[3:end]])
    say(sprintf("  fit c + C hᵖ (h ≤ 0.2): T → %.4f (p = %.2f), λ → %.3f (p = %.2f)", Th, pT, λh, pλ))
    say("(b) in Δt at h = $htile:")
    Δts = [0.08, 0.04, 0.02, 0.01]
    rt = [spiral(htile, Δt) for Δt in Δts]
    foreach(i -> sayspiral(htile, Δts[i], rt[i]), eachindex(Δts))
    qT, TΔ = richardson(Δts[2:end], [r.T for r in rt[2:end]])
    qλ, λΔ = richardson(Δts[2:end], [r.λ for r in rt[2:end]])
    say(sprintf("  fit c + C Δtᵖ (Δt ≤ 0.04): T → %.4f (p = %.2f), λ → %.3f (p = %.2f)", TΔ, qT, λΔ, qλ))
    # T(h, Δt) ≈ T* + A hᵖ + B Δtᵍ: the h limit at Δt = 0.02 still holds B 0.02ᵍ, which (b) gives
    r02 = rt[findfirst(==(0.02), Δts)]
    T★, λ★ = Th - (r02.T - TΔ), λh - (r02.λ - λΔ)
    say(sprintf("  extrapolated to h, Δt → 0: T* = %.4f, λ* = %.3f, wave speed λ*/T* = %.4f", T★, λ★, λ★ / T★))
    rtile = rt[findfirst(==(Δttile), Δts)]
    say(sprintf("  tile resolution h = %.2f, Δt = %.2f: T %+.2f %%, λ %+.2f %% from the extrapolated values", htile,
                Δttile, 100(rtile.T / T★ - 1), 100(rtile.λ / λ★ - 1)))
    for (h, r) in zip(hs, rh)
        say(sprintf("  h = %.2f, Δt = 0.02: T %+.2f %%, λ %+.2f %% from the extrapolated values, core radius " *
                    "%+.2f %% from h = 0.05", h, 100(r.T / T★ - 1), 100(r.λ / λ★ - 1),
                    100(r.rcore / rh[end].rcore - 1)))
    end
    say(sprintf("\n== 3. Published value: T₀ = 7.382 (Li et al., J. Chem. Phys. 140, 184901, 2014; explicit " *
                "Euler, Δx = 0.2, Δt = 0.002): T* differs by %+.2f %%; at the tile resolution by %+.2f %%",
                100(T★ / 7.382 - 1), 100(rtile.T / 7.382 - 1)))
    (; T★, λ★, rtile)
end

# ---------------------------------------------------------------------------------------------------------------------
# 4. The scroll ring in the cube [0, L]³ (no flux): the 2D broken wave rotated about the vertical axis through the
# centre, i.e. a flat disc of excitation (radius Rf + 3) travelling upwards above a refractory disc. Its rim curls into
# a ring-shaped filament of radius about Rf at mid-height, which emits nested, onion-like wave shells. The filament:
# the segments where u = u★ and v = v★ meet in each tetrahedron; its radius R and height Z are length-weighted means,
# its roundness the largest deviation of a segment from R.
function writevti(file, mesh, h, n, u, v)
    U, V = zeros(Float32, n + 1, n + 1, n + 1), zeros(Float32, n + 1, n + 1, n + 1)
    for (i, x) in enumerate(mesh.x)
        I = CartesianIndex(Tuple(round.(Int, x ./ h) .+ 1))
        U[I], V[I] = u[i], v[i]
    end
    r = range(0, n * h, n + 1)
    vtk_grid(vtk -> (vtk["u"] = U; vtk["v"] = V), file, r, r, r)
end
function writefilament(file, segs)
    pts = zeros(3, 2length(segs))
    for (i, (a, b)) in enumerate(segs)
        pts[:, 2i - 1], pts[:, 2i] = a, b
    end
    vtk_grid(vtk -> nothing, file, pts, [MeshCell(VTKCellTypes.VTK_LINE, [2i - 1, 2i]) for i in eachindex(segs)])
end
function ringstats(segs, L)
    isempty(segs) && return (; R = NaN, Z = NaN, len = 0.0, dev = NaN)
    ℓ = [norm(b - a) for (a, b) in segs]
    mid = [(a + b) / 2 for (a, b) in segs]
    ρ = [hypot(m[1] - L / 2, m[2] - L / 2) for m in mid]
    R = sum(ℓ .* ρ) / sum(ℓ)
    (; R, Z = sum(ℓ .* getindex.(mid, 3)) / sum(ℓ), len = sum(ℓ), dev = maximum(abs, ρ .- R))
end

function scroll(h, Δt; L, Rf, T, snaps = Float64[], volume = Float64[], name = "bz")
    tw = time()
    n = round(Int, L / h)
    mesh = cubemesh(range(0, L, n + 1), range(0, L, n + 1), range(0, L, n + 1))
    S = Scheme(bz, mesh, Du, Dv, Δt)
    uv = [brokenwave(SA[x[3], Rf + 3 - hypot(x[1] - L / 2, x[2] - L / 2)], L / 2 + 4.5, 0.0) for x in mesh.x]
    u, v = first.(uv), last.(uv)
    say(sprintf("  cube [0, %g]³, h = %.3f, Δt = %.3f: %d vertices, %d tetrahedra, set-up %.0f s", L, h, Δt,
                length(u), length(mesh.cells), time() - tw))
    c = L / 2
    P = Probes([nearest(mesh, p) for p in (SA[c, c, c + 8], SA[c, c, c - 8], SA[c + 13, c, c], SA[c, c - 13, c])], u)
    bal, umin, umax, vmin, vmax = Ref(0.0), Inf, -Inf, Inf, -Inf
    hist = []
    every = round(Int, 0.5 / Δt)
    for s in 1:round(Int, T / Δt)
        step!(S, u, v; balance = bal)
        t = s * Δt
        record!(P, u, t, Δt, u★)
        if s % every == 0 || any(τ -> abs(τ - t) < Δt / 2, snaps)
            (a, b), (e, d) = extrema(u), extrema(v)
            umin, umax, vmin, vmax = min(umin, a), max(umax, b), min(vmin, e), max(vmax, d)
            segs = filament(mesh, u, v, u★, v★)
            r = ringstats(segs, L)
            push!(hist, (t, r))
            s % 2every == 0 && say(sprintf("  t = %6.2f: filament R = %.3f, Z = %.3f, length %.2f (2πR = %.2f), " *
                                           "roundness %.2f, %d segments; u ∈ [%.4f, %.4f], v ∈ [%.4f, %.4f]; " *
                                           "CG %.1f/step; %.0f s", t, r.R, r.Z, r.len, 2π * r.R, r.dev,
                                           length(segs), a, b, e, d, S.Su.iters[] / s, time() - tw))
            if any(τ -> abs(τ - t) < Δt / 2, snaps)
                k = findfirst(τ -> abs(τ - t) < Δt / 2, snaps)
                writevti(joinpath(out, "$(name)_$k"), mesh, h, n, u, v)
                writefilament(joinpath(out, "$(name)_filament_$k"), segs)
                if any(τ -> abs(τ - t) < Δt / 2, volume)
                    X = Field(mesh, P1)
                    writevtk(joinpath(out, "$(name)_$k"), mesh; u = FEFunction(X, copy(u)), v = FEFunction(X, copy(v)))
                end
                say(sprintf("    snapshot %d at t = %.3f written", k, t))
            end
        end
    end
    pers = reduce(vcat, [diff(ts)[max(1, end - 1):end] for ts in P.times if length(ts) >= 3]; init = Float64[])
    (; hist, T = isempty(pers) ? NaN : mean(pers), Tspread = isempty(pers) ? NaN : maximum(abs, pers .- mean(pers)),
     umin, umax, vmin, vmax, bal = bal[], cg = S.Su.iters[] / round(Int, T / Δt), time = time() - tw)
end

# Ring radius and height averaged over one rotation period Tp (the tip line circles the filament at the core radius).
function averaged(hist, Tp)
    ts = [h[1] for h in hist]
    map(filter(t -> t >= ts[1] + Tp - 1e-9, ts)) do t
        w = findall(τ -> t - Tp < τ <= t + 1e-9, ts)
        (t, mean([hist[i][2].R for i in w]), mean([hist[i][2].Z for i in w]))
    end
end

function part_scroll(h, Δt, Tp; L = 48.0, Rf = 8.0, T = 31.0, snaps = T .- [2, 1, 0] .* Tp / 6, coarse = 0.4)
    say("\n== 4. 3D scroll ring (period averages over Tp = $(round(Tp, digits = 3)); R, Z of the tip line u = u★, " *
        "v = v★)")
    runs = []
    for (hh, Δtt, sn) in ((coarse, Δt, Float64[]), (h, Δt, snaps))
        say(hh == h ? "tile resolution:" : "coarser companion run (to show that the ring dynamics converge):")
        r = scroll(hh, Δtt; L, Rf, T, snaps = sn, volume = isempty(sn) ? sn : sn[2:2])
        av = averaged(r.hist, Tp)
        say("  t, R̄, Z̄ (averages over the preceding period):")
        for k in 1:length(av)
            (k == 1 || k == length(av) || abs(av[k][1] / Tp - round(av[k][1] / Tp)) < 0.26 / Tp) &&
                say(sprintf("    t = %6.2f: R̄ = %6.3f, Z̄ = %6.3f", av[k]...))
        end
        sel = filter(a -> a[1] >= 2Tp, av)                      # after the ring has formed
        tt, R2 = [a[1] for a in sel], [a[2]^2 for a in sel]
        fit = [ones(length(tt)) tt] \ R2
        fz = [ones(length(tt)) tt] \ [a[3] for a in sel]
        say(sprintf("  for t ≥ 2Tp: d(R̄²)/dt = %.3f, i.e. the filament tension coefficient b = -½ d(R²)/dt = " *
                    "%.3f (dR/dt = -b/R; b < 0: negative tension, the ring expands); drift dZ̄/dt = %.3f", fit[2],
                    -fit[2] / 2, fz[2]))
        say(sprintf("  period at 4 probes (last 2 periods each) %.4f (spread ±%.1e); u ∈ [%.4f, %.4f], " *
                    "v ∈ [%.4f, %.4f]; |Δ ∫u| in the diffusion steps ≤ %.0e (relative); CG %.1f iterations/step; " *
                    "%.0f s", r.T, r.Tspread, r.umin, r.umax, r.vmin, r.vmax, r.bal, r.cg, r.time))
        push!(runs, (; r, av, b = -fit[2] / 2))
    end
    a1, a2 = runs[1].av[end], runs[2].av[end]
    say(sprintf("  h = %.2f against h = %.2f at t = %.2f: R̄ %.3f vs %.3f, Z̄ %.3f vs %.3f, b %.3f vs %.3f, " *
                "period %.4f vs %.4f", coarse, h, a1[1], a1[2], a2[2], a1[3], a2[3], runs[1].b, runs[2].b, runs[1].r.T,
                runs[2].r.T))
end

# ---------------------------------------------------------------------------------------------------------------------
const htile, Δttile = 0.3, 0.02                                 # the tile's resolution (see the header)

"nagumo" in parts && part_nagumo()
ref = "spiral" in parts ? part_spiral(htile, Δttile) : nothing
"scroll" in parts && part_scroll(htile, Δttile, ref === nothing ? 7.43 : ref.rtile.T)
if "quick" in parts                                             # a coarse test of the 3D pipeline
    say("\n== quick: coarse scroll ring")
    part_scroll(0.5, 0.08, 7.43; L = 24.0, Rf = 4.0, T = 12.0, coarse = 0.8)
end

say(sprintf("\nrun time %.0f s, peak memory (max RSS) %.1f GB, %d threads", time() - t0, Sys.maxrss() / 2^30,
            Threads.nthreads()))
write(joinpath(out, parts == ["nagumo", "spiral", "scroll"] ? "checks.txt" : "checks_$(join(parts, '_')).txt"),
      take!(report))

function dot_k(a::Vector{Float64}, b::Vector{Float64}, n::Int)
    acc = 0.0
    i = 1
    while i <= n
        acc = acc + a[i] * b[i]
        i = i + 1
    end
    return acc
end

function matmul_k(A::Matrix{Float64}, B::Matrix{Float64}, n::Int)
    result = zeros(Float64, n, n)
    r = 1
    while r <= n
        c = 1
        while c <= n
            cell = 0.0
            k = 1
            while k <= n
                cell = cell + A[r, k] * B[k, c]
                k = k + 1
            end
            result[r, c] = cell
            c = c + 1
        end
        r = r + 1
    end
    return result
end

function softmax_k(xs::Vector{Float64}, n::Int)
    m = xs[1]
    i = 2
    while i <= n
        if xs[i] > m
            m = xs[i]
        end
        i = i + 1
    end
    s = 0.0
    i = 1
    while i <= n
        s = s + exp(xs[i] - m)
        i = i + 1
    end
    out = zeros(Float64, n)
    i = 1
    while i <= n
        out[i] = exp(xs[i] - m) / s
        i = i + 1
    end
    return out
end

function build(kernel::String, n::Int)
    if kernel == "dot"
        xs = [Float64(i % 7) * 0.5 for i in 0:(n-1)]
        ys = [Float64(i % 5) * 0.25 for i in 0:(n-1)]
        return (xs, ys)
    elseif kernel == "matmul"
        A = [Float64((r * n + c) % 7) * 0.5 for r in 0:(n-1), c in 0:(n-1)]
        B = [Float64((r + c) % 5) * 0.25 for r in 0:(n-1), c in 0:(n-1)]
        return (A, B)
    else
        xs = [Float64((i * 13) % 29) * 0.1 - 1.4 for i in 0:(n-1)]
        return (xs,)
    end
end

function main()
    kernel = ARGS[1]
    n = parse(Int, ARGS[2])
    calls = parse(Int, ARGS[3])
    args = build(kernel, n)
    if kernel == "dot"
        r = sum(args[1] .* args[2])
        t0 = time_ns()
        for _ in 1:calls
            r = sum(args[1] .* args[2])
        end
        t1 = time_ns()
        println(r, " ", (t1 - t0) / 1000.0)
    elseif kernel == "matmul"
        r = args[1] * args[2]
        t0 = time_ns()
        for _ in 1:calls
            r = args[1] * args[2]
        end
        t1 = time_ns()
        println(r[1, 1] + r[n, n], " ", (t1 - t0) / 1000.0)
    else
        r = begin xs = args[1]; e = exp.(xs .- maximum(xs)); e ./ sum(e) end
        t0 = time_ns()
        for _ in 1:calls
            r = begin xs = args[1]; e = exp.(xs .- maximum(xs)); e ./ sum(e) end
        end
        t1 = time_ns()
        println(r[1], " ", (t1 - t0) / 1000.0)
    end
end

main()

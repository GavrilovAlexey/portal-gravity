import cupy as cp

complex_potentials_kernel = cp.ElementwiseKernel(
    in_params="X point, raw X starts, raw X ends, raw T parameters, T TOLERANCE",
    out_params="X complex_potential",
    operation="""
        int n = starts.size();
        T l;
        X z, norm_direct;

        for (int j = 0; j < n; j++) {
            l = abs(ends[j] - starts[j]);
            norm_direct = (ends[j] - starts[j]) /  l;

            z = (point - starts[j]) * conj(norm_direct);

            complex_potential += (z * log(z) - (z - l) * log(z - l)) * parameters[j];
            complex_potential += X(0, 1) * log(X(1, 0) - l / z) * parameters[n + j];
        }
    """,
    name="complex_potentials_kernel"
)

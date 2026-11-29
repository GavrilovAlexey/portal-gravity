import cupy as cp

field_strengths_kernel = cp.ElementwiseKernel(
    in_params="X point, raw X starts, raw X ends, raw T parameters, T TOLERANCE",
    out_params="X field_strengths",
    operation="""
        int n = starts.size();
        T l;
        X z, norm_direct;

        for (int j = 0; j < n; j++) {
            l = abs(ends[j] - starts[j]);
            norm_direct = (ends[j] - starts[j]) /  l;

            z = (point - starts[j]) * conj(norm_direct);

            field_strengths += log(X(1, 0) - l / conj(z)) * norm_direct * parameters[j];
            field_strengths += X(0, l) / conj(z * (z - l)) * norm_direct * parameters[n + j];
        }
    """,
    name="field_strengths_kernel"
)

import cupy as cp

monopole_flux_difference_coefficients_kernel = cp.ElementwiseKernel(
    in_params="X first_point, X second_point, X first_normal, X second_normal, bool is_upper, X start, X end, T TOLERANCE",
    out_params="T coefficient",
    preamble="#define PI 3.1415927410125732f",
    operation="""
        T l = abs(end - start);
        X norm_direct = (end - start) /  l;
        X z1 = (first_point - start) * conj(norm_direct), z2 = (second_point - start) * conj(norm_direct), term;
        
        term = log(X(1, 0) - l / conj(z1));
        if (0.0 <= z1.real() && z1.real() <= l && abs(z1.imag()) <= TOLERANCE)
            term = X(term.real(), (is_upper ? -PI : PI));
        coefficient += (term * norm_direct * conj(first_normal)).real();
        
        term = log(X(1, 0) - l / conj(z2));
        if (0.0 <= z2.real() && z2.real() <= l && abs(z2.imag()) <= TOLERANCE)
            term = X(term.real(), (is_upper ? -PI : PI));
        coefficient -= (term * norm_direct * conj(second_normal)).real();
    """,
    name="monopole_flux_difference_coefficients_kernel"
)

dipole_flux_difference_coefficients_kernel = cp.ElementwiseKernel(
    in_params="X first_point, X second_point, X first_normal, X second_normal, bool is_upper, X start, X end, T TOLERANCE",
    out_params="T coefficient",
    operation="""
        T l = abs(end - start);
        X norm_direct = (end - start) /  l;
        X z1 = (first_point - start) * conj(norm_direct), z2 = (second_point - start) * conj(norm_direct);

        coefficient += (X(0, l) / conj(z1 * (z1 - l)) * norm_direct * conj(first_normal)).real();
        coefficient -= (X(0, l) / conj(z2 * (z2 - l)) * norm_direct * conj(second_normal)).real();
    """,
    name="dipole_flux_difference_coefficients_kernel"
)

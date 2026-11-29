import cupy as cp

monopole_potential_difference_coefficients_kernel = cp.ElementwiseKernel(
    in_params="X first_point, X second_point, bool is_upper, X start, X end, T TOLERANCE",
    out_params="T coefficient",
    operation="""
        T l = abs(end - start);
        X norm_direct = (end - start) / l;
        X z1 = (first_point - start) * conj(norm_direct), z2 = (second_point - start) * conj(norm_direct);
        
        coefficient += (z1 * log(z1)).real() - ((z1 - l) * log(z1 - l)).real();
        coefficient -= (z2 * log(z2)).real() - ((z2 - l) * log(z2 - l)).real();
    """,
    name="monopole_potential_difference_coefficients_kernel"
)

dipole_potential_difference_coefficients_kernel = cp.ElementwiseKernel(
    in_params="X first_point, X second_point, bool is_upper, X start, X end, T TOLERANCE",
    out_params="T coefficient",
    preamble="#define PI 3.1415927410125732f",
    operation="""   
        T l = abs(end - start);
        X norm_direct = (end - start) / l;
        X z1 = (first_point - start) * conj(norm_direct), z2 = (second_point - start) * conj(norm_direct);       
        
        if (0.0 <= z1.real() && z1.real() <= l && abs(z1.imag()) <= TOLERANCE)
            coefficient += (is_upper ? -PI : PI);
        else
            coefficient += -thrust::arg(X(1, 0) - l / z1);
        
        if (0.0 <= z2.real() && z2.real() <= l && abs(z2.imag()) <= TOLERANCE)
            coefficient -= (is_upper ? -PI : PI);
        else
            coefficient -= -thrust::arg(X(1, 0) - l / z2);
    """,
    name="dipole_potential_difference_coefficients_kernel"
)

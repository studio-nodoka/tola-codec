// Q30 has room for the terminal boundary 1.0. Rounding the coefficient up
// perturbs the scaled cut by less than 65536 / 2^30 = 1/16384. The smallest
// noninteger distance from a true cut to an integer is at least 1/4096.
pub(super) const CUT: [[[u32; 18]; 16]; 5] = {
    let mut table = [[[0; 18]; 16]; 5];
    let mut strength = 0;
    while strength < 5 {
        let mut r = 1;
        while r <= 16 {
            let mut i = 0;
            while i < 18 {
                // Consecutive triples represent the cuts at u-1, u, u+1.
                let h = if i == 0 {
                    0
                } else if i > r {
                    r
                } else {
                    i - 1
                };
                let numerator = 16 * h * r + strength * h * (r - h);
                table[strength][r - 1][i] =
                    ((numerator as u64) << 30).div_ceil((16 * r * r) as u64) as u32;
                i += 1;
            }
            r += 1;
        }
        strength += 1;
    }
    table
};

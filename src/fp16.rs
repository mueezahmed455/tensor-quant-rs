//! IEEE-754 binary16 (f16) <-> binary32 (f32) conversion with round-to-nearest-even.

/// Converts an IEEE-754 `f32` to its `f16` bit representation using round-to-nearest-even.
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return if mant == 0 {
            sign | 0x7C00 // signed inf
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16) // quiet NaN
        };
    }

    // Overflow beyond max finite f16 (exponent > 15, i.e. biased > 142).
    if exp > 142 {
        return sign | 0x7C00;
    }

    // Normal f16 range: unbiased exponent [-14, 15], biased [113, 142].
    if exp >= 113 {
        let h_exp = (exp - 112) as u32;
        let h_mant = mant >> 13;
        let rem = mant & 0x1FFF;
        let round_up = u32::from(rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0));
        // Overflow of h_mant naturally carries into h_exp (and into inf at h_exp == 31).
        return sign | (((h_exp << 10) | h_mant) + round_up) as u16;
    }

    // Subnormal f16 range: unbiased [-25, -15], biased [102, 112].
    // At exp == 102, only mant > 0 rounds up to smallest subnormal 0x0001 (2^-24).
    if exp >= 102 {
        let m = mant | 0x0080_0000;
        let shift = (126 - exp) as u32; // 14..=24
        let h_mant = m >> shift;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let round_up = u32::from(rem > half || (rem == half && (h_mant & 1) != 0));
        return sign | (h_mant + round_up) as u16;
    }

    sign // underflow to signed zero
}

/// Converts an IEEE-754 `f16` bit representation to `f32` losslessly.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = (h & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }

    if exp == 31 {
        return if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (mant << 13))
        };
    }

    let f_exp = ((exp as u32) + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

//! Stateless deterministic hashing. Independent of `rand` versions so worlds stay stable.

#[inline]
pub const fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[inline]
pub const fn combine(seed: u64, value: u64) -> u64 {
    mix64(
        seed ^ value
            .wrapping_add(0x9e3779b97f4a7c15)
            .wrapping_add(seed << 6)
            .wrapping_add(seed >> 2),
    )
}

#[inline]
pub const fn hash2(seed: u64, a: i64, b: i64) -> u64 {
    combine(combine(seed, a as u64), b as u64)
}

#[inline]
pub const fn hash3(seed: u64, a: i64, b: i64, c: i64) -> u64 {
    combine(hash2(seed, a, b), c as u64)
}

/// Maps a hash to `[0, 1)`.
#[inline]
pub fn unit_f32(h: u64) -> f32 {
    (h >> 40) as f32 * (1.0 / (1u32 << 24) as f32)
}

/// FNV-1a, used to turn string salts into numbers at compile time.
pub const fn fnv1a(s: &str) -> u64 {
    let bytes = s.as_bytes();
    let mut h: u64 = 0xcbf29ce484222325;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x100000001b3);
        i += 1;
    }
    h
}

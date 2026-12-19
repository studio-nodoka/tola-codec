use super::*;
use std::arch::x86_64::*;
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2")]
pub(super) unsafe fn scores(m: &Model, buf: &[u8], state: &mut State, at: usize) -> [i16; BITS] {
    // The tables have exactly 256 rows indexed by bytes. The near
    // sum wraps modulo 2^16. Although individual terms can be large,
    // only the final signed low word is used by the probability model.
    let prev = &mut state.prev;
    let mut s = [0i16; BITS];
    unsafe {
        let mut lo = [_mm512_setzero_si512(); 4];
        let mut hi = lo;
        for x in 0..8 {
            for j in 0..4 {
                let i = x * 4 + j;
                let row = m
                    .trails
                    .get_unchecked(*buf.get_unchecked(HISTORY - 32 + i) as usize)
                    .as_ptr()
                    .add(56 + (32 - i) * 8);
                lo[j] = _mm512_add_epi16(lo[j], _mm512_loadu_si512(row.cast()));
                hi[j] = _mm512_add_epi16(hi[j], _mm512_loadu_si512(row.add(32).cast()));
            }
        }
        let sum = |v: [__m512i; 4]| {
            _mm512_add_epi16(_mm512_add_epi16(v[0], v[1]), _mm512_add_epi16(v[2], v[3]))
        };
        _mm512_storeu_si512(s.as_mut_ptr().cast(), sum(lo));
        _mm512_storeu_si512(s.as_mut_ptr().add(32).cast(), sum(hi));
    }
    unsafe {
        // A queue of 128 predictions advances by 8 positions per call.
        // Bytes just committed contribute at shifts 5..12. The first 88
        // taps are zero, so a byte never depends on uncommitted bits.
        let q = state.queue.as_mut_ptr().cast::<i32>();
        if at == HISTORY {
            // Reconstruct interpolation history from the same prefix used by the impulse.
            let mut starts = _mm256_setzero_si256();
            for i in 0..124 {
                let v = m.far.get_unchecked(buf[i] as usize).as_ptr().add(124 - i);
                starts = _mm256_add_epi32(starts, _mm256_loadu_si256(v.cast()));
            }
            _mm256_storeu_ps(prev.as_mut_ptr(), _mm256_cvtepi32_ps(starts));
            for i in 0..116 {
                let t = m
                    .far
                    .get_unchecked(buf[i + 4] as usize)
                    .as_ptr()
                    .add(HISTORY - i);
                for j in (0..=i).step_by(16) {
                    let a = _mm512_loadu_si512(q.add(j).cast());
                    _mm512_storeu_si512(
                        q.add(j).cast(),
                        _mm512_add_epi32(a, _mm512_loadu_si512(t.add(j).cast())),
                    );
                }
            }
        }
        let mut sums = [_mm512_setzero_si512(); 8];
        for k in 0..8 {
            let ptr = m
                .far
                .get_unchecked(buf[HISTORY - 1 - k] as usize)
                .as_ptr()
                .add(5 + k);
            for j in 0..8 {
                sums[j] = _mm512_add_epi32(sums[j], _mm512_loadu_si512(ptr.add(16 * j).cast()));
            }
        }
        let first = _mm512_add_epi32(_mm512_loadu_si512(q.cast()), sums[0]);
        let knots = _mm512_castsi512_si256(first);
        _mm256_storeu_si256(q.cast(), _mm512_extracti64x4_epi64::<1>(first));
        for j in 1..8 {
            let next = _mm512_add_epi32(_mm512_loadu_si512(q.add(16 * j).cast()), sums[j]);
            _mm512_storeu_si512(q.add(16 * j - 8).cast(), next);
        }
        _mm256_storeu_si256(q.add(120).cast(), _mm256_setzero_si256());
        let half = _mm256_cvtepi32_ps(knots);
        let row =
            _mm512_insertf32x8::<1>(_mm512_castps256_ps512(_mm256_loadu_ps(prev.as_ptr())), half);
        _mm256_storeu_ps(prev.as_mut_ptr(), half);
        let mut sums = [_mm512_setzero_ps(); 4];
        let mut idx = _mm512_set_epi32(2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1);
        for i in 0..8 {
            let v = _mm512_broadcast_f32x8(_mm256_loadu_ps(m.kernel[i].as_ptr()));
            for j in 0..4 {
                let a = _mm512_permutexvar_ps(
                    _mm512_add_epi32(idx, _mm512_set1_epi32(j as i32 * 2)),
                    row,
                );
                sums[j] = _mm512_fmadd_ps(v, a, sums[j]);
            }
            idx = _mm512_add_epi32(idx, _mm512_set1_epi32(1));
        }
        for j in 0..4 {
            let q = _mm512_cvtepi32_epi16(_mm512_cvtps_epi32(sums[j]));
            let ptr = s.as_mut_ptr().add(j * 16).cast();
            _mm256_storeu_si256(ptr, _mm256_add_epi16(_mm256_loadu_si256(ptr), q));
        }
    }
    s
}
type V = __m256i;
#[inline(always)]
unsafe fn transpose(v: &mut [V; 8]) {
    // Interleave adjacent rows, then pairs, then groups of four and eight.
    unsafe {
        macro_rules! mix {
            ($n:expr,$a:ident,$b:ident) => {{
                let mut tmp = [_mm256_setzero_si256(); 8];
                for j in 0..4 {
                    let k = j % $n + 2 * $n * (j / $n);
                    tmp[(j / $n) * 2 * $n + j % $n] = $a(v[k], v[k + $n]);
                    tmp[(j / $n) * 2 * $n + j % $n + $n] = $b(v[k], v[k + $n]);
                }
                *v = tmp;
            }};
        }
        mix!(1, _mm256_unpacklo_epi16, _mm256_unpackhi_epi16);
        mix!(2, _mm256_unpacklo_epi32, _mm256_unpackhi_epi32);
        mix!(4, _mm256_unpacklo_epi64, _mm256_unpackhi_epi64);
        let t = *v;
        for j in 0..8 {
            let k = (j as u32).reverse_bits() as usize >> 29;
            v[j] = t[k];
        }
    }
}

// A decision depends on the previous bit in its own channel. Alternating
// two independent groups lets the CPU overlap their table reads.
struct Group {
    span: __m512i,
    code: __m512i,
    offsets: __m512i,
    delay: [V; 3],
    prefix: V,
    bits: V,
    v: [V; 8],
    tape: __m512i,
    loaded: __m512i,
}

// Each offset advances at most two bytes per symbol. A full gather reads
// four bytes even at the last digit. Clamp it to the slice, and check every
// lane's final offset and remainder separately after decoding the block.
#[inline(always)]
unsafe fn digits(src: &[u8], offsets: __m512i) -> __m512i {
    unsafe {
        let lower = _mm512_set1_epi32(src.len() as i32 - 4);
        let pair =
            _mm512_i32gather_epi32::<1>(_mm512_min_epi32(offsets, lower), src.as_ptr().cast());
        let last = _mm512_cmpgt_epi32_mask(offsets, lower);
        _mm512_rol_epi32::<16>(_mm512_mask_srli_epi32::<16>(pair, last, pair))
    }
}
impl Group {
    #[inline(always)]
    unsafe fn begin(
        &mut self,
        m: &Model,
        src: &[u8],
        hist: &[[i16; BITS]; WIDTH],
        start: usize,
        k: usize,
    ) {
        unsafe {
            // One vector per bit, each containing 16 independent scores.
            let mut v = std::array::from_fn(|l| {
                _mm256_set_m128i(
                    _mm_loadu_si128(hist[start + l + 8].as_ptr().add(k * 8).cast()),
                    _mm_loadu_si128(hist[start + l].as_ptr().add(k * 8).cast()),
                )
            });
            transpose(&mut v);
            // Charge the negative impulse once. A set bit then adds twice
            // its weight to the remaining positions in this byte.
            let mut bias = 0i16;
            for j in 1..8 {
                bias = bias.wrapping_sub(m.impulse[j - 1]);
                v[j] = _mm256_add_epi16(v[j], _mm256_set1_epi16(bias));
            }

            self.v = v;
            self.bits = _mm256_setzero_si256();
            self.loaded = self.offsets;
            self.tape = digits(src, self.offsets);
        }
    }
    #[inline(always)]
    unsafe fn step<const PREFIX: bool, const J: usize>(&mut self, m: &Model, src: &[u8]) {
        unsafe {
            let h = self.v[J];
            let idx = if PREFIX {
                let a = _mm256_add_epi16(_mm256_srai_epi16::<7>(h), _mm256_set1_epi16(16));
                let a = _mm256_min_epi16(
                    _mm256_max_epi16(a, _mm256_setzero_si256()),
                    _mm256_set1_epi16(31),
                );
                _mm256_or_si256(
                    a,
                    _mm256_slli_epi16::<5>(_mm256_srli_epi16::<6>(self.prefix)),
                )
            } else {
                let lag = self.delay[0];
                self.delay = [self.delay[1], self.delay[2], h];
                let a = _mm256_add_epi16(_mm256_srai_epi16::<5>(h), _mm256_set1_epi16(64));
                let b = _mm256_add_epi16(_mm256_srai_epi16::<8>(lag), _mm256_set1_epi16(16));
                let clamp = |x, max| {
                    _mm256_min_epu16(
                        _mm256_max_epi16(x, _mm256_setzero_si256()),
                        _mm256_set1_epi16(max),
                    )
                };

                _mm256_or_si256(clamp(a, 127), _mm256_slli_epi16::<7>(clamp(b, 31)))
            };
            // Index ranges are 10+5 bits for the fixed banks and 5+7 bits for the fitted model.
            // The low twelve bits are the requested probability. The
            // adjacent halfword, including the guard, contributes nothing.
            let p = _mm512_and_si512(
                _mm512_i32gather_epi32::<2>(_mm512_cvtepu16_epi32(idx), m.chance.as_ptr().cast()),
                _mm512_set1_epi32(4095),
            );
            // Keep the range and code in the same units. Dropping the low
            // four product bits gives exactly the scalar split, scaled by 16.
            let cut = _mm512_and_si512(
                _mm512_mullo_epi32(_mm512_srli_epi32::<12>(self.span), p),
                _mm512_set1_epi32(-16),
            );
            let mark = _mm512_cmp_epu32_mask::<5>(self.code, cut);
            self.code = _mm512_mask_sub_epi32(self.code, mark, self.code, cut);
            self.span = _mm512_mask_sub_epi32(cut, mark, self.span, cut);
            if PREFIX {
                let z = _mm256_srli_epi16::<1>(self.prefix);
                self.prefix = _mm256_mask_add_epi16(z, mark, z, _mm256_set1_epi16(i16::MIN));
            } else {
                self.bits =
                    _mm256_mask_add_epi16(self.bits, mark, self.bits, _mm256_set1_epi16(1 << J));
            }
            for j in (J + 1)..8 {
                let w = m.impulse[j - J - 1];
                self.v[j] = _mm256_mask_add_epi16(
                    self.v[j],
                    mark,
                    self.v[j],
                    _mm256_set1_epi16(w.wrapping_mul(2)),
                );
            }
            let need = _mm512_cmp_epu32_mask::<1>(self.span, _mm512_set1_epi32(65536));
            {
                if J >= 2 {
                    let refill = _mm512_cmpgt_epi32_mask(
                        _mm512_sub_epi32(self.offsets, self.loaded),
                        _mm512_set1_epi32(2),
                    );
                    if refill != 0 {
                        self.tape = digits(src, self.offsets);
                        self.loaded = self.offsets;
                    }
                }
                self.offsets =
                    _mm512_mask_add_epi32(self.offsets, need, self.offsets, _mm512_set1_epi32(2));
                self.code = _mm512_mask_shldi_epi32::<16>(self.code, need, self.code, self.tape);
                self.tape = _mm512_mask_slli_epi32::<16>(self.tape, need, self.tape);
                self.span = _mm512_mask_slli_epi32::<16>(self.span, need, self.span);
            }
        }
    }
    #[inline(always)]
    unsafe fn finish<const PREFIX: bool>(&self) -> [i16; 16] {
        unsafe {
            std::mem::transmute(if PREFIX {
                _mm256_srli_epi16::<8>(self.prefix)
            } else {
                self.bits
            })
        }
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2")]
pub(super) unsafe fn restore<const PREFIX: bool>(
    m: &Model,
    src: &[u8],
    size: usize,
    carry: &[u8],
    mut plane: Vec<u8>,
) -> std::io::Result<Vec<u8>> {
    let skip = if carry.is_empty() { 0 } else { HISTORY };
    let n = size / WIDTH + skip;
    plane.resize(n * WIDTH, 0);
    let mut low = [0u32; WIDTH];
    let mut pos = [0i32; WIDTH];
    let mut end = [0i32; WIDTH];
    let mut off = WIDTH * 2;
    for i in 0..WIDTH {
        let len = u16::from_le_bytes(src[2 * i..2 * i + 2].try_into().unwrap()) as usize;
        let part = &src[off..off + len];
        let seed = if skip == 0 {
            &part[..HISTORY]
        } else {
            &carry[i * HISTORY..(i + 1) * HISTORY]
        };
        plane[i * n..i * n + HISTORY].copy_from_slice(seed);
        low[i] = super::super::word(&part[HISTORY - skip..]).rotate_left(16);
        pos[i] = (off + HISTORY - skip + 4) as i32;
        off += len;
        end[i] = off as i32;
    }
    assert_eq!(off, src.len());
    unsafe {
        use std::mem::transmute;
        let zero = _mm512_setzero_si512();

        let init = |start: usize| Group {
            span: _mm512_set1_epi32(((FULL - 1) << 4) as i32),
            code: _mm512_loadu_si512(low.as_ptr().add(start).cast()),
            offsets: _mm512_loadu_si512(pos.as_ptr().add(start).cast()),
            delay: [_mm256_setzero_si256(); 3],
            prefix: transmute(std::array::from_fn::<u16, 16, _>(|l| {
                let at = (start + l) * n + HISTORY;
                u16::from_le_bytes(plane[at - 2..at].try_into().unwrap())
            })),
            bits: _mm256_setzero_si256(),
            v: [_mm256_setzero_si256(); 8],
            tape: zero,
            loaded: zero,
        };
        let mut a = init(0);
        let mut b = init(16);
        let mut memory = [State::default(); WIDTH];
        let mut hist = [[0i16; BITS]; WIDTH];
        for t in (HISTORY..n).step_by(8) {
            for (l, h) in hist.iter_mut().enumerate() {
                *h = scores(m, &plane[l * n + t - HISTORY..l * n + t], &mut memory[l], t);
            }
            // Keep the next eight decoded bytes in registers or local
            // scratch. Score adjustments still happen after each byte.
            let mut tile = [[_mm256_setzero_si256(); 8]; 2];
            for k in 0..8 {
                a.begin(m, src, &hist, 0, k);
                b.begin(m, src, &hist, 16, k);
                macro_rules! next {
                    ($($j:literal),*)=>{$(
                        a.step::<PREFIX,$j>(m,src);
                        b.step::<PREFIX,$j>(m,src);
                    )*};
                }
                next!(0, 1, 2, 3, 4, 5, 6, 7);
                let first = a.finish::<PREFIX>();
                let second = b.finish::<PREFIX>();
                tile[0][k] = transmute(first);
                tile[1][k] = transmute(second);
                let mut commit = |l: usize, value: i16| {
                    let byte = value as u8;

                    if k < 7 {
                        let row = m
                            .trails
                            .get_unchecked(byte as usize)
                            .as_ptr()
                            .add(56 - k * 8);
                        let v = hist[l].as_mut_ptr();
                        // Once the first 32 bits are final they no longer need updating.
                        if k < 4 {
                            _mm512_storeu_si512(
                                v.cast(),
                                _mm512_add_epi16(
                                    _mm512_loadu_si512(v.cast()),
                                    _mm512_loadu_si512(row.cast()),
                                ),
                            );
                        }
                        _mm512_storeu_si512(
                            v.add(32).cast(),
                            _mm512_add_epi16(
                                _mm512_loadu_si512(v.add(32).cast()),
                                _mm512_loadu_si512(row.add(32).cast()),
                            ),
                        );
                    }
                };
                if PREFIX {
                    for a in (0..16).step_by(4) {
                        for j in a..a + 4 {
                            commit(j, first[j]);
                            commit(j + 16, second[j]);
                        }
                    }
                } else {
                    for j in 0..16 {
                        commit(j, first[j]);
                    }
                    for j in 0..16 {
                        commit(j + 16, second[j]);
                    }
                }
            }
            // Transpose back to lane order and write eight bytes at once.
            // Both sets of 16 lanes have space for t..t+8 in this iteration.
            for group in 0..2 {
                transpose(&mut tile[group]);
                for r in 0..8 {
                    let lane = group * 16 + r;
                    let octets = _mm256_cvtepi16_epi8(tile[group][r]);
                    _mm_storel_epi64(plane.as_mut_ptr().add(lane * n + t).cast(), octets);
                    _mm_storel_epi64(
                        plane.as_mut_ptr().add((lane + 8) * n + t).cast(),
                        _mm_srli_si128::<8>(octets),
                    );
                }
            }
        }
        for (start, group) in [(0, &a), (16, &b)] {
            let ends = _mm512_loadu_si512(end.as_ptr().add(start).cast());
            if _mm512_cmpneq_epi32_mask(group.offsets, ends) != 0
                || _mm512_cmpneq_epi32_mask(_mm512_srli_epi32::<16>(group.code), zero) != 0
            {
                return Err(std::io::ErrorKind::InvalidData.into());
            }
        }
    }
    // A short final packet has no predecessor. Full packets expose
    // their leading history to the caller to avoid an extra block copy.
    debug_assert!(skip == 0 || size == super::super::BLOCK);
    Ok(plane)
}

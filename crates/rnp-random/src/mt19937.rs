//! The Mersenne Twister, MT19937.
//!
//! Ported from `numpy/random/src/mt19937/mt19937.{h,c}`, `mt19937-jump.{h,c}`
//! and `numpy/random/_mt19937.pyx`. The seeding routines derive from the
//! reference implementation (Copyright (C) 1997 - 2002, Makoto Matsumoto and
//! Takuji Nishimura) and from Robert Kern's RandomKit, the jump from "Efficient
//! Jump Ahead for F2-Linear Random Number Generators" by Haramoto, Matsumoto,
//! Nishimura, Panneton and L'Ecuyer (2008).

use crate::bitgen::{BitGen, SeedableBitGen};
use crate::error::{RandomError, Result};
use crate::seed_sequence::{IntoSeedSequence, SeedSequence, generate_state_u32};

/// Number of 32-bit words in the state (`RK_STATE_LEN`).
const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908b0df;
const UPPER_MASK: u32 = 0x80000000;
const LOWER_MASK: u32 = 0x7fffffff;

/// Most significant bit set, which assures a non-zero initial state.
const FIRST_KEY_WORD: u32 = 0x80000000;

/// The Mersenne Twister, the only bit generator with 32-bit output and the one
/// behind the legacy `RandomState`.
///
/// The fields are the entries of NumPy's state dictionary; every combination of
/// values is valid.
///
/// ```
/// use rnp_random::{BitGen, Mt19937};
///
/// // np.random.MT19937(1234).random_raw()
/// assert_eq!(Mt19937::new(1234).next_raw(), 517043487);
/// // np.random.RandomState(1234)._bit_generator.random_raw()
/// assert_eq!(Mt19937::with_legacy_seed(1234).next_u32(), 822569775);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mt19937 {
    /// The state words.
    pub key: [u32; N],
    /// Index of the next unused word of `key`; a new block is generated if
    /// there is none.
    pub pos: i32,
}

/// The new value of a word from its old value `cur`, the word after it and the
/// word `M` places ahead.
#[inline]
fn twist(cur: u32, next: u32, ahead: u32) -> u32 {
    let y = (cur & UPPER_MASK) | (next & LOWER_MASK);
    ahead ^ (y >> 1) ^ ((y & 1).wrapping_neg() & MATRIX_A)
}

impl Mt19937 {
    /// Seeds a new generator through a [`SeedSequence`].
    pub fn new(seed: impl IntoSeedSequence) -> Mt19937 {
        Mt19937::from_seed_sequence(&seed.into_seed_sequence())
    }

    /// Creates the generator from `seed_sequence.generate_state(624, np.uint32)`.
    pub fn from_seed_words(words: &[u32; N]) -> Mt19937 {
        // The position is a quirk of NumPy's constructor, which stores the
        // last value of its loop variable. The first draw uses the last word.
        let mut rng = Mt19937 {
            key: [0; N],
            pos: N as i32 - 1,
        };
        rng.replace_key(words);
        rng
    }

    /// Creates the generator behind `numpy.random.RandomState(seed)`.
    pub fn with_legacy_seed(seed: u32) -> Mt19937 {
        let mut rng = Mt19937 {
            key: [0; N],
            pos: 0,
        };
        rng.legacy_seed(seed);
        rng
    }

    /// Replaces the state words and keeps the position, which is what
    /// `MT19937._legacy_seeding(None)` does with 624 words of fresh entropy.
    pub fn replace_key(&mut self, words: &[u32; N]) {
        self.key = *words;
        self.key[0] = FIRST_KEY_WORD;
    }

    /// Reseeds with an integer (`mt19937_seed`), as `RandomState(seed)` does.
    pub fn legacy_seed(&mut self, seed: u32) {
        // Knuth's PRNG as used in the Mersenne Twister reference implementation.
        let mut word = seed;
        for (i, slot) in self.key.iter_mut().enumerate() {
            *slot = word;
            word = 1812433253u32
                .wrapping_mul(word ^ (word >> 30))
                .wrapping_add(i as u32 + 1);
        }
        self.pos = N as i32;
    }

    /// Reseeds with an array (`mt19937_init_by_array`), as `RandomState([...])`
    /// does. Fails if `init_key` is empty.
    pub fn legacy_seed_by_array(&mut self, init_key: &[u32]) -> Result<()> {
        if init_key.is_empty() {
            return Err(RandomError::value("Seed must be non-empty"));
        }
        self.legacy_seed(19650218);
        let mt = &mut self.key;
        let mut i = 1;
        let mut j = 0;
        for _ in 0..N.max(init_key.len()) {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1664525))
                .wrapping_add(init_key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                mt[0] = mt[N - 1];
                i = 1;
            }
            if j >= init_key.len() {
                j = 0;
            }
        }
        for _ in 0..N - 1 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1566083941))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                mt[0] = mt[N - 1];
                i = 1;
            }
        }
        mt[0] = FIRST_KEY_WORD;
        Ok(())
    }

    /// Replaces all state words by their successors (`mt19937_gen`).
    #[cold]
    #[inline(never)]
    fn generate(&mut self) {
        let key = &mut self.key;
        for i in 0..N - M {
            key[i] = twist(key[i], key[i + 1], key[i + M]);
        }
        for i in N - M..N - 1 {
            key[i] = twist(key[i], key[i + 1], key[i + M - N]);
        }
        key[N - 1] = twist(key[N - 1], key[0], key[M - 1]);
    }

    #[inline]
    fn next(&mut self) -> u32 {
        // A position that is out of range in either direction starts a block.
        let pos = if (self.pos as u32 as usize) < N {
            self.pos as usize
        } else {
            self.generate();
            0
        };
        self.pos = pos as i32 + 1;
        let mut y = self.key[pos];
        // Tempering.
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^ (y >> 18)
    }

    /// Moves the state as if `2**128` 32-bit draws had been made
    /// (`mt19937_jump_state`).
    pub fn jump(&mut self) {
        if self.pos as u32 as usize >= N {
            self.pos = 0;
        }
        let start = self.pos as usize;
        // The state seen as a ring that begins at the current position.
        let mut ring = self.key;
        ring.rotate_left(start);

        // Horner's scheme: `acc = f(state)`, where a multiplication by the
        // indeterminate is one step of the generator and an addition is an
        // exclusive or of the rings.
        let mut degree = POLY_COEF.len() * 32 - 1;
        while !poly_coef(degree) {
            degree -= 1;
        }
        let mut acc = self.key;
        let mut pos = start;
        for i in (0..degree).rev() {
            acc[pos] = twist(acc[pos], acc[(pos + 1) % N], acc[(pos + M) % N]);
            pos = (pos + 1) % N;
            if poly_coef(i) {
                let (head, tail) = acc.split_at_mut(pos);
                for (a, r) in tail.iter_mut().chain(head).zip(&ring) {
                    *a ^= r;
                }
            }
        }
        self.key = acc;
        self.pos = pos as i32;
    }

    /// A new generator, moved `jumps * 2**128` draws ahead. Zero or fewer jumps
    /// copy the state.
    pub fn jumped(&self, jumps: isize) -> Mt19937 {
        let mut jumped = self.clone();
        for _ in 0..jumps {
            jumped.jump();
        }
        jumped
    }
}

impl SeedableBitGen for Mt19937 {
    const NAME: &'static str = "MT19937";

    fn from_seed_sequence(seed: &SeedSequence) -> Mt19937 {
        let mut words = [0; N];
        generate_state_u32(seed.pool(), &mut words);
        Mt19937::from_seed_words(&words)
    }
}

impl BitGen for Mt19937 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let high = self.next() as u64;
        high << 32 | self.next() as u64
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.next()
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        let a = (self.next() >> 5) as i32;
        let b = (self.next() >> 6) as i32;
        (a as f64 * 67108864.0 + b as f64) / 9007199254740992.0
    }

    #[inline]
    fn next_raw(&mut self) -> u64 {
        self.next() as u64
    }
}

/// Whether the jump polynomial has the monomial of the given degree.
#[inline]
fn poly_coef(degree: usize) -> bool {
    POLY_COEF[degree / 32] >> (degree % 32) & 1 != 0
}

/// Coefficients of the polynomial for a jump of 2**128 steps, 32 per word, lowest first.
#[rustfmt::skip]
static POLY_COEF: [u32; 624] = [
    1927166307, 3044056772, 2284297142, 2820929765, 651705945, 69149273, 3892165397, 2337412983,
    1219880790, 3207074517, 3836784057, 189286826, 1049791363, 3916249550, 2942382547,
    166392552, 861176918, 3246476411, 2302311555, 4273801148, 29196903, 1363664063, 3802562022,
    2600400244, 3090369801, 4040416970, 1432485208, 3632558139, 4015816763, 3013316418,
    551532385, 3592224467, 3479125595, 1195467127, 2391032553, 2393493419, 1482493632,
    1625159565, 748389672, 4042774030, 2998615036, 3393119101, 2177492569, 2265897321,
    2507383006, 3461498961, 2003319700, 1942857197, 1455226044, 4097545580, 529653268,
    3204756480, 2486748289, 495294513, 3396001954, 2643963605, 2655404568, 3881604377,
    624710790, 3443737948, 1941294296, 2139259604, 3368734020, 422436761, 3602810182,
    1384691081, 3035786407, 2551797119, 537227499, 65486120, 642436100, 2023822537, 2515598203,
    1122953367, 2882306242, 1743213032, 321965189, 336496623, 2436602518, 3556266590,
    1055117829, 463541647, 743234441, 527083645, 2606668346, 2274046499, 2761475053, 2760669048,
    2538258534, 487125077, 3365962306, 3604906217, 2714700608, 680709708, 2217161159,
    1614899374, 3710119533, 3201300658, 3752620679, 2755041105, 3129723037, 1247297753,
    2812642690, 4114340845, 3485092247, 2752814364, 3586551747, 4073138437, 3462966585,
    2924318358, 4061374901, 3314086806, 2640385723, 744590670, 3007586513, 3959120371,
    997207767, 3420235506, 2092400998, 3190305685, 60965738, 549507222, 3784354415, 3209279509,
    1238863299, 2605037827, 178570440, 1743491299, 4079686640, 2136795825, 3435430548,
    1679732443, 1835708342, 2159367000, 1924487218, 4059723674, 996192116, 2308091645,
    1336281586, 674600050, 1642572529, 1383973289, 2202960007, 3165481279, 3385474038,
    2501318550, 2671842890, 3084085109, 3475033915, 1551329147, 4101397249, 1205851807,
    3641536021, 3607635071, 1609126163, 2910426664, 3324508658, 4244311266, 254034382,
    1258304384, 1914048768, 1358592011, 527610138, 3072108727, 4289413885, 1417001678,
    2445445945, 896462712, 339855811, 3699378285, 2529457297, 3049459401, 2723472429,
    2838633181, 2520397330, 3272339035, 1667003847, 3742634787, 942706520, 2301027215,
    1907791250, 2306299096, 1021173342, 1539334516, 2907834628, 3199959207, 1556251860,
    3642580275, 2355865416, 285806145, 867932457, 1177354172, 3291107470, 4022765061,
    1613380116, 588147929, 650574324, 1236855601, 1371354511, 2085218212, 1203081931, 420526905,
    1022192219, 2903287064, 2470845899, 3649873273, 2502333582, 3972385637, 4246356763,
    199084157, 1567178788, 2107121836, 4293612856, 1902910177, 332397359, 83422598, 3614961721,
    456321943, 2277615967, 2302518510, 3258315116, 2521897172, 3900282042, 4186973154,
    3146532165, 2299685029, 3889120948, 1293301857, 187455105, 3395849230, 913321567,
    3093513909, 1440944571, 1923481911, 338680924, 1204882963, 2739724491, 2886241328,
    2408907774, 1299817192, 2474012871, 45400213, 553186784, 134558656, 2180943666, 2870807589,
    76511085, 3053566760, 2516601415, 4172865902, 1751297915, 1251975234, 2964780642,
    1412975316, 2739978478, 2171013719, 637935041, 975972384, 3044407449, 3111425639,
    1938684970, 2860857400, 13419586, 2772079268, 3484375614, 3184054178, 159924837, 1386213021,
    2765617231, 2523689118, 1283505218, 3510789588, 4125878259, 2990287597, 2152014833,
    3084155970, 2815101609, 1932985704, 114887365, 1712687646, 2550515629, 3299051916,
    2022747614, 2143630992, 2244188960, 3309469192, 3234358520, 800720365, 3278176634,
    554357439, 2415629802, 1620877315, 2389462898, 2229691332, 1007748450, 1966873768,
    2264971043, 1214524156, 346854700, 3471905342, 3984889660, 4034246840, 216712649,
    4027196762, 3754772604, 2121785562, 2347070732, 7457687, 1443375102, 683948143, 2940226032,
    3211475670, 2836507357, 774899409, 1588968308, 780438009, 3278878781, 2217181540,
    2184194887, 1642129086, 69346830, 297114710, 3841068188, 2631265450, 4167492314, 2613519651,
    1388582503, 2171556668, 1201873758, 2698772382, 207791958, 3936134563, 3725025702,
    3306317801, 1055730422, 4069230694, 1767821343, 4252407395, 2422583118, 3158834399,
    3754582617, 1112422556, 376187931, 3137549150, 712221089, 3300799453, 3868250200,
    1165257666, 2494837767, 131304831, 1619349427, 1958236644, 3678218946, 3651007751,
    2261987899, 1567368524, 2193599522, 3034394674, 2994602555, 3072727647, 889094521,
    1089692095, 1822324824, 3876999182, 1703361286, 902229515, 4213728487, 3838170364,
    672727494, 2240733828, 3858539469, 1149254245, 4166055926, 4193525313, 1709921593,
    2278290377, 3190784116, 2919588882, 1012709717, 3640562031, 2931984863, 3515665246,
    250577343, 1147230194, 1183856202, 3734511989, 3243867808, 3499383067, 2985115159,
    2036821626, 3298159553, 2726542838, 1686910320, 1778823772, 965412224, 233509772,
    3843098861, 1312622954, 500855830, 2950562091, 1915683607, 3405781138, 596073719,
    2195150546, 3381728478, 546426436, 3527890868, 2324975353, 2241074266, 3992514859,
    2576108287, 4077653225, 2632319392, 3127212632, 917000669, 2498161805, 3980835128,
    2259526768, 1083920509, 1187452089, 97018536, 3056075838, 2059706760, 2373335692, 182196406,
    2136713111, 1762080153, 1572125803, 1145919955, 1023966754, 3921694345, 1632005969,
    1418372326, 354407429, 2438288265, 1620072033, 1586320921, 1044153697, 969324572, 613487980,
    4230993062, 397726764, 2194259193, 735511759, 2066049260, 88093248, 1562536153, 2114157419,
    3630951546, 589238503, 3120654384, 2521793793, 2746692127, 2557723425, 889897693,
    2778878177, 643269509, 3342389831, 19218890, 3442706236, 3314581273, 3503147052, 1546343434,
    1448529060, 529038801, 2748942264, 2213019208, 111314040, 2488697563, 1180642808,
    2605272289, 4207476668, 1502558669, 2972370981, 4204339995, 1046225278, 992840610,
    3847290298, 2387673094, 2221565747, 1045901716, 3997739302, 1556952765, 1103336648,
    279418400, 2711316466, 2336215718, 2317900806, 974624729, 909575434, 1675610631, 1922393214,
    2054896570, 3197007361, 3932554569, 1008619802, 3349254938, 113511461, 932630384,
    2098759268, 3436837432, 3119972401, 1612590197, 2281609013, 4174211248, 4016332246,
    2097525539, 1398632760, 1543697535, 2419227174, 1676465074, 2882923045, 23216933, 808195649,
    3690720147, 484419260, 2254772642, 2975434733, 288528113, 204598404, 589968818, 3021152400,
    2463155141, 1397846755, 157285579, 4230258857, 2469135246, 625357422, 3435224647, 465239124,
    1022535736, 2823317040, 274194469, 2214966446, 3661001613, 518802547, 2293436304,
    1335881988, 2247010176, 1856732584, 1088028094, 1877563709, 1015352636, 1700817932,
    2960695857, 1882229300, 1666906557, 1838841022, 3983797810, 1667630361, 385998221,
    241341791, 403550441, 2629200403, 3552759102, 2029750442, 2247999048, 2726665298,
    2507798776, 2419064129, 1266444923, 526255242, 2384866697, 1886200981, 3954956408,
    2171436866, 2295200753, 1047315850, 1967809707, 2860382973, 3918334466, 3057439479,
    952682588, 1925559679, 3112119050, 3833190964, 1430139895, 2089165610, 3009202424,
    3989186157, 3395807230, 347600520, 120428923, 3017004655, 1384933954, 303039929, 234010146,
    2278760249, 315514836, 3987659575, 1239335668, 2387869477, 3885908826, 1983922602,
    698609264, 3009002846, 1520611399, 809159940, 3089771783, 374838722, 2789914419, 2500831937,
    3751970335, 4279852547, 2362894437, 1588814060, 1671213155, 434218829, 2126587176,
    2002526422, 2756464095, 141700479, 2965974322, 2211530172, 992085992, 1943691492,
    2705131817, 2519208889, 1938768395, 3949294294, 354046666, 2158272751, 602858583, 0,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn any_position_is_safe() {
        let rng = Mt19937::with_legacy_seed(1);
        for pos in [-1, i32::MIN, 625, i32::MAX] {
            let mut other = rng.clone();
            other.pos = pos;
            assert_eq!(other.next_u32(), rng.clone().next_u32());
            assert_eq!(other.pos, 1);
            other.pos = pos;
            other.jump();
        }
    }

    #[test]
    fn empty_seed_array() {
        let mut rng = Mt19937::new(0);
        let before = rng.clone();
        let err = rng.legacy_seed_by_array(&[]).unwrap_err();
        assert_eq!(err.message(), "Seed must be non-empty");
        assert_eq!(rng, before);
    }

    #[test]
    fn replacing_the_key_keeps_the_position() {
        let mut rng = Mt19937::with_legacy_seed(3);
        rng.next_u64();
        rng.replace_key(&[7; N]);
        assert_eq!((rng.key[0], rng.key[1], rng.pos), (0x80000000, 7, 2));
        assert_eq!(rng.jumped(0), rng);
        assert_eq!(rng.jumped(-3), rng);
    }
}

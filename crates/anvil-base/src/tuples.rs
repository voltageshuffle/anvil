//! `all_tuples!` / `all_tuples_enumerated!`: invoke a macro once per tuple arity, for `impl`s over tuples. Plain
//! `macro_rules!`, so no proc-macro build.
//!
//! `all_tuples!(m, start, end, A, B)` calls `m!` for each arity in `start..=end` (`start` is 0 or 1), with one
//! parenthesised group per element: `m!()`, `m!((P0, Q0))`, `m!((P0, Q0), (P1, Q1))`, ... With a single ident the
//! groups are bare idents (`m!(P0, P1)`). The idents given only choose the column count (one to three); the names
//! are fixed per column (`P0..`, `Q0..`, `R0..`), at most 20 elements. `all_tuples_enumerated!(m, start, end, A, B)`
//! (two columns, at most 16 elements) prefixes each element with its index and names the columns `P0..` / `p0..`:
//! `m!((0, P0, p0), (1, P1, p1))`.

/// Calls the macro `$m` for tuple arities `$start..=$end`; see the module docs.
#[macro_export]
macro_rules! all_tuples {
    ($m:ident, $start:tt, $end:tt, $a:ident) => {
        $crate::__tuples!(@start $start, $m, $end, [P0 P1 P2 P3 P4 P5 P6 P7 P8 P9 P10 P11 P12 P13 P14 P15 P16 P17 P18 P19]);
    };
    ($m:ident, $start:tt, $end:tt, $a:ident, $b:ident) => {
        $crate::__tuples!(@start $start, $m, $end, [(P0, Q0) (P1, Q1) (P2, Q2) (P3, Q3) (P4, Q4) (P5, Q5) (P6, Q6) (P7, Q7) (P8, Q8) (P9, Q9) (P10, Q10) (P11, Q11) (P12, Q12) (P13, Q13) (P14, Q14) (P15, Q15) (P16, Q16) (P17, Q17) (P18, Q18) (P19, Q19)]);
    };
    ($m:ident, $start:tt, $end:tt, $a:ident, $b:ident, $c:ident) => {
        $crate::__tuples!(@start $start, $m, $end, [(P0, Q0, R0) (P1, Q1, R1) (P2, Q2, R2) (P3, Q3, R3) (P4, Q4, R4) (P5, Q5, R5) (P6, Q6, R6) (P7, Q7, R7) (P8, Q8, R8) (P9, Q9, R9) (P10, Q10, R10) (P11, Q11, R11) (P12, Q12, R12) (P13, Q13, R13) (P14, Q14, R14) (P15, Q15, R15) (P16, Q16, R16) (P17, Q17, R17) (P18, Q18, R18) (P19, Q19, R19)]);
    };
}

/// Like [`all_tuples!`] with two columns, each element prefixed by its index.
#[macro_export]
macro_rules! all_tuples_enumerated {
    ($m:ident, $start:tt, $end:tt, $a:ident, $b:ident) => {
        $crate::__tuples!(@start $start, $m, $end, [(0, P0, p0) (1, P1, p1) (2, P2, p2) (3, P3, p3) (4, P4, p4) (5, P5, p5) (6, P6, p6) (7, P7, p7) (8, P8, p8) (9, P9, p9) (10, P10, p10) (11, P11, p11) (12, P12, p12) (13, P13, p13) (14, P14, p14) (15, P15, p15)]);
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __tuples {
    (@start 0, $m:ident, $end:tt, $rows:tt) => {
        $m!();
        $crate::__tuples!(@fuel $end, $m, [], $rows);
    };
    (@start 1, $m:ident, $end:tt, $rows:tt) => {
        $crate::__tuples!(@fuel $end, $m, [], $rows);
    };
    // One `x` of fuel per arity to emit: the literal `$end` is matched, as `macro_rules!` cannot count.
    (@fuel 0, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, []); };
    (@fuel 1, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x]); };
    (@fuel 2, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x]); };
    (@fuel 3, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x]); };
    (@fuel 4, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x x]); };
    (@fuel 5, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x x x]); };
    (@fuel 6, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x x x x]); };
    (@fuel 7, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x x x x x]); };
    (@fuel 8, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x x x x x x]); };
    (@fuel 9, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x x x x x x x]); };
    (@fuel 10, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x x x x x x x x]); };
    (@fuel 11, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x x x x x x x x x]); };
    (@fuel 12, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x x x x x x x x x x]); };
    (@fuel 13, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x x x x x x x x x x x]); };
    (@fuel 14, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x x x x x x x x x x x x]); };
    (@fuel 15, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x x x x x x x x x x x x x]); };
    (@fuel 16, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x x x x x x x x x x x x x x]); };
    (@fuel 17, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x x x x x x x x x x x x x x x]); };
    (@fuel 18, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x x x x x x x x x x x x x x x x]); };
    (@fuel 19, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x x x x x x x x x x x x x x x x x]); };
    (@fuel 20, $($rest:tt)*) => { $crate::__tuples!(@run $($rest)*, [x x x x x x x x x x x x x x x x x x x x]); };
    (@run $m:ident, [$($acc:tt)*], [$r:tt $($rows:tt)*], [$f:tt $($fuel:tt)*]) => {
        $m!($($acc,)* $r);
        $crate::__tuples!(@run $m, [$($acc)* $r], [$($rows)*], [$($fuel)*]);
    };
    (@run $m:ident, [$($acc:tt)*], $rows:tt, []) => {};
}

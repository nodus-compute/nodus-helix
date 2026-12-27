# Golden Rattle sources (from the stage-7 handoff)

`lib.rt` and `toy-main.rt` are the verified Rattle sources from the stage-7
handoff (`artifacts/captain-pl/handoffs/jam_01MAV6Z6HPXMNPE2KKJKR8MQGW/rattle-kernels/`),
copied verbatim as the golden reference for `helix emit --rattle` (N3).
The five list-kernel functions emitted by `helix emit --rattle rattle/inputs/*.hx`
match the `#[total]` blocks in `lib.rt` exactly (a test enforces it). The
scalar `inc` maps Helix's i64 to Rattle `i64` (the toy's `u8` is the handoff's
narrower choice, not the general mapping).

# PTX-bound obligation inventory

24/24 unchanged files parsed and CFG-lifted.
Parse and lift statuses record executions of TensorLean's frontend.
The three ReLU² theorems check the resulting constructor terms, including eight
predicated and eight unpredicated global sites in each direction (16-bit accesses).
Raw PTX counts include param loads and branches. Frontend counts can reflect expansions.
The no-sync prerequisite is not a deadlock-freedom theorem. The structural proofs do not
prove executed addresses, one-writer coverage, termination, DRF or numerical tolerance.
The JSON includes site, predicate, address register, displacement and byte width for ReLU².
See [the layout audit](spec_layout_audit.md) for a separate bounded Z3 address replay.

| Target | Entry | SHA-256 | Inst | LD | ST | Sync | Atomic | Shared | Strong | Parse | Lift | Structural |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| sm_90a | masked_softmax_backward | 88948d9231699a322872650e96fc6f6ec33222f53717e2c4e04162b89ae6587d | 138 | 25 | 8 | 0 | 0 | 0 | 0 | proved | proved | unknown |
| sm_90a | softcap_cross_entropy | f23f55236fdb32b731aecb50b0025a2ffe30d354458bcd21662bd6a6bbeee7fe | 1104 | 36 | 28 | 30 | 0 | 1 | 0 | proved | proved | unknown |
| sm_90a | moe_gather_reduce | c8f04004204861e4038d85c38ffa3913e33c3d34ede468d4d7d1155b5ee318b6 | 298 | 46 | 8 | 0 | 0 | 0 | 0 | proved | proved | unknown |
| sm_90a | fused_add_rmsnorm | 378a158cc0f036bff46660c65bbff1db5e2c65f29b375f1138cc6e550e65f06d | 387 | 19 | 4 | 15 | 0 | 1 | 0 | proved | proved | unknown |
| sm_90a | half_rope_qk | 0a3732852c13b3e7bd2e46709957a8f7f1a5bf4b58d73bb8395c607b8293ae06 | 590 | 66 | 32 | 0 | 0 | 0 | 0 | proved | proved | unknown |
| sm_90a | zero_centered_rmsnorm | b04251d651cebab17e47d43a64f7983bea80a3b56f7ff24cb30e5dec51c22a16 | 296 | 34 | 20 | 15 | 0 | 1 | 0 | proved | proved | unknown |
| sm_90a | fused_relu2 | 300ea3564a77c88149e633a89a8b01bdf517e210f9db9078c6971255ea479516 | 219 | 19 | 16 | 0 | 0 | 0 | 0 | proved | proved | proved |
| sm_90a | moe_route_histogram | b6686db4f587ee5f4adbad221a74278744621ac2272a041372ac88cef2953999 | 592 | 13 | 2 | 58 | 2 | 1 | 2 | proved | proved | unknown |
| sm_100a | masked_softmax_backward | c69766daf2ab0a1aa3d1904e2a30e5b5369e5eb1f187f9c83ba90186bc98bd76 | 138 | 25 | 8 | 0 | 0 | 0 | 0 | proved | proved | unknown |
| sm_100a | softcap_cross_entropy | 38fe9be3c4c19d14739ec53844ea27dcbed15d0ad03f29cade8f3083f181d67a | 1104 | 36 | 28 | 30 | 0 | 1 | 0 | proved | proved | unknown |
| sm_100a | moe_gather_reduce | dd130221b014194b72b4785001e5f40a5f5207dfa53cbb257bd978e239b33039 | 298 | 46 | 8 | 0 | 0 | 0 | 0 | proved | proved | unknown |
| sm_100a | fused_add_rmsnorm | 4a6fbc2595575dc06d5539179b2800217f923aa97b00d5cc7e9b5fa667d38ace | 387 | 19 | 4 | 15 | 0 | 1 | 0 | proved | proved | unknown |
| sm_100a | half_rope_qk | 124eb652a6bae9882b7ef15dd6a3b230cd73b525ad726d3aecf9a35c6352188a | 590 | 66 | 32 | 0 | 0 | 0 | 0 | proved | proved | unknown |
| sm_100a | zero_centered_rmsnorm | 0cfaa6aeb44d3078e5ebe6ea29f804e454faaf2f1da55dbd82ccaaa467b88772 | 296 | 34 | 20 | 15 | 0 | 1 | 0 | proved | proved | unknown |
| sm_100a | fused_relu2 | 71306553b36b7a61f2d4196e2c0bac91f7da9391507f6cb4df2b56be9320dd4a | 219 | 19 | 16 | 0 | 0 | 0 | 0 | proved | proved | proved |
| sm_100a | moe_route_histogram | 15743f1f746f4352e3142837c965fcc182d662e84d22a02e8cfd2c7b55dbfc14 | 592 | 13 | 2 | 58 | 2 | 1 | 2 | proved | proved | unknown |
| sm_103a | masked_softmax_backward | 666944aef59ae95f828c0fb7576ca7096ad67b1e3572ec8857adc37187d2e1fd | 138 | 25 | 8 | 0 | 0 | 0 | 0 | proved | proved | unknown |
| sm_103a | softcap_cross_entropy | e6f367a6236d55e9e068a603439e9409f73720441f1ed8a986b984236154fc9d | 1104 | 36 | 28 | 30 | 0 | 1 | 0 | proved | proved | unknown |
| sm_103a | moe_gather_reduce | 8cfa663f13558fc23832906cf2a3d520ae1bf205b4c1b18bc25cffcac9d9661f | 298 | 46 | 8 | 0 | 0 | 0 | 0 | proved | proved | unknown |
| sm_103a | fused_add_rmsnorm | 3ea8f57ab7f249a98220a868deaacd0ee641e9eb243ae14d19084b8745bc0728 | 387 | 19 | 4 | 15 | 0 | 1 | 0 | proved | proved | unknown |
| sm_103a | half_rope_qk | b43c0c8f36f58ba0222d11d8e597870089c63cb1162932ee3a38761ae383fe85 | 590 | 66 | 32 | 0 | 0 | 0 | 0 | proved | proved | unknown |
| sm_103a | zero_centered_rmsnorm | 692fb49f7862498344a0b777d14bc64731cd248f24ea7a650491125a7c492c51 | 296 | 34 | 20 | 15 | 0 | 1 | 0 | proved | proved | unknown |
| sm_103a | fused_relu2 | 0768427f5596d2666161e0997b070f5179716f6adfdf474cb3f3aaae1d04a871 | 219 | 19 | 16 | 0 | 0 | 0 | 0 | proved | proved | proved |
| sm_103a | moe_route_histogram | 10a42add4678f5b7ff69bae8fc1d3166c5faebfb7b6fce2a80d9a7e9d928096c | 592 | 13 | 2 | 58 | 2 | 1 | 2 | proved | proved | unknown |

## Kernel-checked theorems

- `HaloProofCore.relu_sm90_structural`: propext.
- `HaloProofCore.relu_sm100_structural`: propext.
- `HaloProofCore.relu_sm103_structural`: propext.

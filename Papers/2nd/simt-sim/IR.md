*Prepared by `Hermes/DeepSeek-v4.1-Flash`*

# SIMT-Sim IR (`SIMT-IR`) — Version 1

`SIMT-IR` is a small, static, per-thread SSA intermediate representation for kernels compiled from CUDA, HIP, and MUSA. It is deliberately not a vendor ISA and not a dynamic execution trace. A frontend lowers PTX, MUSA LLVM IR, or AMDGPU LLVM IR into `SIMT-IR`; the simulator executes `SIMT-IR` for a launch and machine profile and emits a dynamic warp trace for the timing core.

Keeping the kernel IR per-thread and static is what makes it retargetable: the same kernel can run with 32-thread NVIDIA warps, 64- or 32-thread AMD wavefronts, and 128-thread MUSA warps. Warp formation, active masks, and resolved addresses are runtime trace data, not properties of this file.

Example: `IRs/reduction.simt-sim`.

## Design rules

- One kernel per file; one entry block; SSA values are per thread.
- All values are explicitly typed.
- Memory pointers carry an address space and an element type.
- Global load/store cache policy is explicit: `default`, `ca`, `cg`, `cs`, or `nc`.
- No vendor-specific opcodes or intrinsics.
- Warp width is not baked into the IR. `warpsize`, `laneid`, and `warpid` are runtime builtins, and `shfl` takes an explicit width operand.
- The IR describes thread-level behavior. Divergence, active masks, warp scheduling, and memory addresses are resolved by the interpreter.
- A value must be defined before use. `phi` is required at control-flow joins.

## File structure

A file is a sequence of directives followed by labeled basic blocks:

```text
version 1
kernel <name>
param %arg : <type>
launch block_threads=<int> grid_blocks=<int> registers_per_thread=<int> shared_bytes_per_block=<int>
shared %name : <type>[<count>]

entry:
  <instruction>
  ...

<label>:
  <instruction>
  ...
```

- `version` must be `1`.
- `grid_blocks` must be `1` in version 1.
- `shared` declares a static shared-memory array. Its total size should match `shared_bytes_per_block`.
- `param` names are kernel parameters; pointer parameters use `ptr<global, T>`.
- `registers_per_thread` is launch metadata used for occupancy. It is not an SSA count.

## Lexical rules

- Comments start with `#` and run to end of line.
- SSA names are `%` followed by letters, digits, `_`, or `.`: `%tid`, `%acc.1`.
- Labels are bare identifiers followed by `:`: `entry:`, `warp_loop:`.
- Instructions are one per line.
- Integer and floating-point literals may appear as operands. Their type is determined by the instruction result type.
- Blank lines are ignored.

## Types

| Type | Meaning |
|---|---|
| `i1` | predicate |
| `i8`, `i16`, `i32`, `i64` | integer |
| `f16`, `f32`, `f64` | floating point |
| `ptr<space, T>` | pointer to `T` in address space `space` |
| `void` | no result (used only implicitly by stores, barriers, branches) |

Address spaces:

| Space | Meaning |
|---|---|
| `global` | device global memory |
| `shared` | per-block shared memory |
| `local` | per-thread local memory |
| `constant` | constant memory |

Version 1 has no structs, arrays in registers, or vector types. A shared array is declared with `shared`; a global array is passed as a pointer.

## Builtins

Builtins produce SSA values:

```text
%d = tid.x : i32
%d = tid.y : i32
%d = tid.z : i32
%d = ctaid.x : i32
%d = ctaid.y : i32
%d = ctaid.z : i32
%d = ntid.x : i32
%d = ntid.y : i32
%d = ntid.z : i32
%d = nctaid.x : i32
%d = laneid : i32
%d = warpid : i32
%d = warpsize : i32
```

`tid.*` is the thread index within the block. `ctaid.*` is the block index. `ntid.*` and `nctaid.*` are block and grid dimensions.

For a block, let `linear_tid = tid.x + tid.y * ntid.x + tid.z * ntid.x * ntid.y`. Then:

```text
laneid  = linear_tid % warpsize
warpid  = linear_tid / warpsize
warpsize = the machine warp size from the YAML profile
```

## Constants and arithmetic

```text
%d = const <type> <literal>
%d = add  %a, %b : <type>
%d = sub  %a, %b : <type>
%d = mul  %a, %b : <type>
%d = fma  %a, %b, %c : <type>
%d = div  %a, %b : <type>
%d = rem  %a, %b : <type>
%d = and  %a, %b : <type>
%d = or   %a, %b : <type>
%d = xor  %a, %b : <type>
%d = shl  %a, %b : <type>
%d = shr  %a, %b : <type>        # logical right shift
%d = sar  %a, %b : <type>        # arithmetic right shift
%d = cvt  <dst-type> %a : <src-type>
%d = icmp.<pred> %a, %b : <type>  # -> i1
%d = fcmp.<pred> %a, %b : <type>  # -> i1
%d = select %cond, %a, %b : <type>
```

Predicates for `icmp` and `fcmp`: `eq`, `ne`, `lt`, `le`, `gt`, `ge`.

## Memory operations

Pointers are computed with `gep`, which adds an element index to a typed pointer:

```text
%d = gep %base, %index : ptr<space, T>
```

Loads and stores are typed by the element type:

```text
%d = ld.<space>[.<policy>] <type> %ptr
st.<space>[.<policy>] <type> %ptr, %value
```

Examples:

```text
%p = gep %x, %tid : ptr<global, f32>
%v = ld.global f32 %p
%v2 = ld.global.nc f32 %p
st.global f32 %out, %sum
```

- `policy` is allowed on global accesses: `default`, `ca`, `cg`, `cs`, `nc`.
- If omitted, policy is `default`.
- `ld.shared`, `st.shared`, `ld.local`, `st.local`, `ld.constant` have no policy suffix.
- `gep` uses element counts, not bytes. The interpreter uses the element size of `T`.
- Pointer arithmetic beyond `gep` is not part of version 1.
- Atomics, fences, prefetch, and texture operations are deferred.

## Warp and block synchronization

```text
%d = shfl.down <type> %value, %delta, %width
%d = shfl.up   <type> %value, %delta, %width
%d = shfl.xor  <type> %value, %mask, %width
%d = shfl.idx  <type> %value, %src_lane, %width
bar.sync
```

- `width` must be a power of two and at most `warpsize`.
- `shfl` operates on active lanes; the interpreter supplies the active mask.
- `bar.sync` waits for all active threads in the block.
- No implicit synchronization exists.
- Warp vote/match operations and named barriers are deferred.

## Control flow

```text
br label %target
cbr %cond, label %true_target, label %false_target
%d = phi <type> [ %value, %pred ], [ %value, %pred ], ...
ret
```

- Every block ends with `br`, `cbr`, or `ret`.
- A `phi` takes one incoming value per predecessor block.
- `%cond` is `i1`.
- Version 1 has no function calls, recursion, or device function pointers.

## Example kernel

`IRs/reduction.simt-sim` is a block-wide sum reduction:

- one block, 256 threads;
- one input element per thread, so `N == block_threads`;
- warp reduction using `shfl.down` with `width = warpsize`;
- one partial sum per warp stored in shared memory;
- thread 0 sums the per-warp partials.

The sample works for NVIDIA 32-thread warps (eight partials), AMD 64-thread wavefronts (four partials), and MUSA 128-thread warps (two partials), because the warp loop uses `warpsize` rather than a hardcoded 32.

## Relation to the dynamic trace

The timing core does not consume `SIMT-IR` directly. The interpreter runs the kernel for a launch configuration and machine profile and emits one record per dynamic warp instruction:

```text
warp_id, pc, op_class, dst_regs, src_regs,
mem_space, cache_policy, resolved_address, access_width,
active_mask, is_barrier, is_branch
```

That trace is where warp size, active masks, and concrete addresses become visible. `SIMT-IR` stays portable; the trace is target-specific.

## Deferred for later versions

- Atomics, fences, volatile accesses, and memory ordering
- Warp vote, ballot, match, and aggressive shuffle variants
- Dynamic shared memory
- Device function calls and recursion
- Vector types and packed operations
- Texture/surface operations
- Tensor-core and asynchronous-copy operations
- Unstructured control flow beyond labeled `br`/`cbr`

New operations must be added without silently changing the meaning of version 1.

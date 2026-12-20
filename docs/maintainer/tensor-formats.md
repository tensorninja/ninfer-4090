# NInfer Persistent Tensor Numeric Formats

This reference defines the persistent numeric tensor formats accepted by current `.ninfer`
artifacts: their logical words, quantization semantics, canonical reference encoders where
applicable, and conformance boundaries. Container framing, physical byte layouts, checkpoint
assignment, kernels, and runtime-state codecs are defined separately.

## 1. Registered formats

NInfer has fourteen persistent numeric tensor formats in six categories.

Direct scalar formats preserve one logical scalar word per tensor element:

| Canonical name | Category | Logical width | Logical meaning |
|---|---|---:|---|
| `BF16` | direct floating point | 16 | bfloat16 bit encoding |
| `FP32` | direct floating point | 32 | IEEE-754 binary32 |
| `I32` | direct signed integer | 32 | 32-bit two's-complement integer |

Grouped quantized-weight formats preserve signed codes plus one scale per logical group:

| Canonical name | Code width | Group size | Legal signed codes | Scale | Full-group logical bits/weight |
|---|---:|---:|---:|---|---:|
| `Q4G64_F16S` | 4 | 64 | `[-8, 7]` | one binary16 scale/group | 4.25 |
| `Q5G64_F16S` | 5 | 64 | `[-16, 15]` | one binary16 scale/group | 5.25 |
| `Q6G64_F16S` | 6 | 64 | `[-32, 31]` | one binary16 scale/group | 6.25 |
| `W8G32_F16S` | 8 | 32 | `[-127, 127]` | one binary16 scale/group | 8.50 |

Two affine formats preserve Muse Glimmer's trained uint4 codes and two binary16 words per
group. Each group covers consecutive columns of one weight row. Neither format rounds the
offset to an integer, searches for scales or requantizes the checkpoint:

| Canonical name | Group size | Words, in order | Logical weight (FP32 arithmetic) | Bits/weight |
|---|---:|---|---|---:|
| `Q4G256_F16SO` | 256 | scale, fractional offset | `BF16((q + offset) * scale)` | 4.125 |
| `Q4G32_F16SM` | 32 | scale, minimum | `BF16(q * scale + minimum)` | 5 |

For both formats, `affine-n8-k128-v1` stores an unpadded `[N,K]` matrix in two consecutive
planes. The first is a byte array `[N/8,K/128,8,4,4,4]` in C order. Byte `[r,h,i,l,j,b]`
holds row `8*r+i`, column `128*h+32*j+4*l+b` in its low nibble and the column 16 places
later in its high nibble. The second plane is `[N/8,K/group,8,2]` little-endian binary16,
indexed by row tile, group, row within the tile and word. Both A8 and BF16 projections read
this layout. For a `Q4G256_F16SO` embedding, `affine-row-v1` instead stores `[N,K/2]`
bytes (even column in the low nibble), then `[N,K/256,2]` binary16 words. A gather can
therefore read a whole row in two contiguous spans over PCIe. All divisions are exact.

The super-block codebook weight format stores 4-bit indices into a fixed 16-entry codebook, a
signed 6-bit integer scale per sub-block of 32, and a binary16 scale per super-block of 256
(Section 3.4):

| Canonical name | Index width | Super-block | Sub-block | Sub-scale | Super-scale | Full-block logical bits/weight |
|---|---:|---:|---:|---|---|---:|
| `NL4B256_F16S` | 4 | 256 | 32 | signed 6-bit `[-32, 31]` | one binary16/super-block | 4.25 |

The block-scaled floating-point weight format is:

| Canonical name | Code | K group | Block scale | Global field |
|---|---|---:|---|---|
| `NVFP4` | E2M1, 4 bits/weight | 16 | one E4M3FN word/group | one positive FP32 weight divisor |

Three expert-plane formats store individual components of an already quantized bank:

| Canonical name | Logical word | Value |
|---|---:|---|
| `E2M1` | 4 bits | Signed code, magnitude indexed by bits 0–2: `0, .5, 1, 1.5, 2, 3, 4, 6`; bit 3 is the sign. |
| `E4M3FN` | 8 bits | E4M3 finite encoding, including signed zero and the two NaN words (Section 3.3). |
| `UE8M0` | 8 bits | Unsigned biased exponent: `2^(word-127)` for `0..254`; `255` denotes NaN. |

The converter preserves every word. These three formats describe a single code or scale plane,
not a reconstructed weight. The [Inkling contract](inkling-2-mini-artifact.md) binds the planes
and FP32 outer scales. It does not reinterpret the single-divisor `NVFP4` format.

This is a closed registry, not a template from which arbitrary scalar types, bit widths, and group
sizes may be constructed. In particular, `FP16`, `I64`, `Q4G32_F16S`, `Q6G128_F16S`, and
`W8G64_F16S` do not become valid merely because their components look familiar. The use of a
binary16 scale inside the four grouped signed-integer formats does not register `FP16` as a direct
tensor format.

NInfer does not reserve entries for hypothetical formats. A future format is added only for a real
selected checkpoint target, after its numerical contract, cited upstream quality evidence where
quantization is involved, storage path, and useful kernels on the current execution platform are
known. Registry membership
means that a logical representation is allowed; it does not imply that every tensor role, operator,
layout, shape, checkpoint, or GPU can consume it.

The design deliberately preserves the currently used group sizes. Q4, Q5, and Q6 share one G64
group geometry, allowing their converter, codec, and kernel structures to share the same grouping
model. W8 retains the single implemented G32 geometry. The registered Qwen3.8-27B target provides
the current implementation evidence for these choices. These are accepted project geometries, not
claims that G64 or G32 is universally optimal.

NInfer does not undertake an independent model-quality research campaign to qualify formats or
checkpoint recipes. Quantization quality decisions rely on credible evidence from model publishers,
upstream implementations, or existing public evaluations. NInfer remains responsible for local
artifact validation, independent codec and operator correctness, actual loading and execution,
runtime stability, memory use, and end-to-end prefill and decode performance. Those local checks do
not substitute for, or claim to be, an independent model-quality study.

The encoder profile in Section 7 is the one local quality decision. A change of encoder keeps the
formats, bytes and kernels, so it is judged directly by its effect on the model: next-token KL
divergence and top-1 agreement against the source BF16 checkpoint on held-out conversations.

## 2. Terms and ownership

The registry keeps the following concerns separate.

### 2.1 Persistent numeric format

A **persistent numeric format** defines the logical words needed to recover a numeric tensor from
an artifact. The closed registry contains direct scalar formats, grouped signed-integer formats,
the super-block codebook format `NL4B256_F16S`, the block-scaled `NVFP4` format and expert-plane
formats. It does not identify a tensor's model role, physical byte
layout, or supported consumer.

### 2.2 Direct scalar format

A **direct scalar format** assigns one fixed-width logical word to every logical tensor coordinate.
It defines the value of that word without a group, scale, zero point, or reconstruction step. `BF16`,
`FP32`, and `I32` are direct scalar formats.

The adjective “direct” does not require a particular physical layout or prohibit a registered
lossless storage transformation. It means only that layout decoding recovers the original logical
word rather than a quantized approximation of another word.

### 2.3 Quantization scheme

A **quantization scheme** defines only the persistent logical representation of a quantized weight:

- the code domain;
- the group axis and group size;
- the scale type and scale granularity;
- the validity rules for codes and scales;
- the mathematical reconstruction of each represented weight.

The eight quantized names above identify schemes in this sense. Their meanings are immutable: a
consumer must not infer a different zero point, scale geometry, code range, or reconstruction rule
from context.

### 2.4 Encoder profile

An **encoder profile** defines how source floating-point values are converted into the codes and
scales of a scheme. Scale selection, rounding order, calibration, clipping, and error optimization
belong here.

NInfer defines one canonical encoder profile for the four grouped signed-integer schemes in
Section 7: an importance-weighted binary16 scale search. The checkpoint recipe supplies the
importance vector for each matrix. A checkpoint-specific process may use another documented encoder
to produce one of those schemes, for example an upstream error-optimized recipe. That does not
create a new quantization scheme if the resulting persistent codes and binary16 scales obey the same
logical contract.

`NL4B256_F16S` has its own canonical encoder profile, `SUPERBLOCK_CODEBOOK_SEARCH_V1`, in Section
3.4. It takes the same importance vectors as Section 7.

`NVFP4` has the exact decode contract in Section 3.3, but no NInfer-owned canonical source-to-NVFP4
encoder. Its current checkpoint recipe copies already selected E2M1, E4M3FN, and FP32 divisor words
from its fixed source and validates them without requantization. Encoder provenance must not be
confused with decoder semantics.

Direct formats also separate representation from conversion. For example, the `BF16` format does
not decide whether an FP32 source is rounded, truncated, or rejected. Any conversion from a source
type to a different direct format belongs to the checkpoint recipe.

### 2.5 Checkpoint numeric recipe

A **checkpoint numeric recipe** decides which source tensors use which registered direct formats or
quantization schemes and encoder profiles. It also owns source-type conversion, cited upstream
quality evidence, sensitive-tensor selection, mixed-precision policy, tensor-specific value
restrictions, and source-checkpoint identity.

The recipe is checkpoint-specific. Selecting `Q4G64_F16S` for one tensor says nothing about another
tensor, another checkpoint in the same model family, or a differently shaped variant. Choosing
`BF16` for one norm or `I32` for one index tensor likewise says nothing about any other tensor. Role
names such as control, norm, expert map, or recurrent parameter are recipe metadata, not numeric
format variants.

### 2.6 Storage layout

A **storage layout** maps direct logical words or quantized codes and scales to bytes. It owns,
among other things:

- bit and byte packing;
- plane ordering and interleaving;
- row, tile, expert, or kernel-native ordering;
- physical padding and alignment;
- endianness and any layout-specific validation metadata.

One format may have more than one deliberately supported layout, but every layout must decode to
exactly the same direct words or logical codes and scales. The currently registered layouts are
`contiguous-le-v1` for direct words, `row-split-k128-v1` for grouped signed-integer formats,
`row-record-k128-v1` for 128-wide Q4/W8 lookup rows, `superblock-k256-v1` for `NL4B256_F16S`,
`blockscale-k16-m128x4-v1` for `NVFP4`, and `expert-plane-row-major-v1` for expert planes.
Their byte order, plane packing, padding, swizzle, divisor
placement, and alignment rules belong to the layout registry, not to the numeric formats.

### 2.7 Compute profile and kernel support

A **compute profile** owns observable input and output types, explicitly semantic casts or
quantization boundaries, determinism requirements, and operator-level numerical tolerances. Kernel
operand and accumulator precision, tiling, Tensor Core use, internal reduction trees, private
staging or materialization, split strategy, fusion schedule, launch geometry, and hardware dispatch
remain implementation choices. Exact or bitwise operations may require an exact observable result;
that requirement does not turn a floating-point oracle into a prescribed internal evaluation order.

Consequently, `W8G32_F16S` means neither W8A8 nor FP16 output, and `F16S` says nothing about the
activation type. A kernel is usable only for an explicitly supported combination of numeric format,
storage layout, operator semantics, shape regime, compute profile, and current execution platform.
This support matrix is a closed whitelist, not the Cartesian product of separately known
components. There is no generic fallback obligation for another combination.

### 2.8 Runtime-state codec

KV-cache quantization, activation quantization, temporary kernel compression, recurrent state, and
communication formats are runtime-state codecs. They are outside this persistent-tensor registry
even if they also use signed integers and grouped scales. In particular, an INT8 KV-cache format
must not be labeled `W8G32_F16S` merely because some of its fields look similar.

## 3. Canonical identities and format semantics

### 3.1 Direct scalar formats

#### BF16

`BF16` is the bfloat16 bit encoding. Its abstract 16-bit word has one sign bit at bit 15, an 8-bit
exponent at bits 14 through 7 with bias 127, and a 7-bit trailing fraction at bits 6 through 0.

Its value classes are:

- exponent zero and fraction zero: positive or negative zero according to the sign bit;
- exponent zero and nonzero fraction: a subnormal value
  `(-1)^sign * fraction * 2^-133`;
- exponent 1 through 254: a normal value
  `(-1)^sign * 2^(exponent-127) * (1 + fraction/2^7)`;
- exponent 255 and fraction zero: positive or negative infinity;
- exponent 255 and nonzero fraction: NaN, including its sign, quiet/signaling bit, and payload.

Equivalently, its exact expansion to binary32 places the 16-bit logical word in the high 16 bits of
a binary32 word and appends 16 zero low bits. `BF16` is not IEEE binary16/FP16.

All 65,536 logical BF16 words are valid at the format layer. Positive and negative zero remain
distinct words. Infinity and NaN are also representable, and a direct layout must recover their
original logical words without canonicalizing a NaN payload or changing its quiet/signaling bit.
Whether a particular model tensor permits non-finite values is a checkpoint-recipe constraint, not
a different BF16 format. A compute operation is not required to preserve a NaN payload unless its
compute profile says so.

#### FP32

`FP32` is IEEE-754 binary32: one sign bit at bit 31, an 8-bit exponent at bits 30 through 23 with
bias 127, and a 23-bit trailing fraction at bits 22 through 0. Its zeros, subnormals, normal values,
infinities, and NaNs have the standard binary32 interpretation; the minimum positive subnormal is
`2^-149`.

All 2^32 logical words are valid at the format layer. As with BF16, signed zeros, infinities, and
NaN payloads remain distinct persistent words. Tensor-specific restrictions on non-finite values
belong to the checkpoint recipe, while compute-time propagation belongs to the compute profile.

#### I32

`I32` is a 32-bit two's-complement signed integer. For an abstract unsigned logical word `u`:

```text
value = u                         if u < 2^31
value = u - 2^32                  otherwise
```

Every 32-bit word is valid, and the value interval is `[-2147483648, 2147483647]`. `I32` has no
scale, zero point, saturation behavior, sentinel convention, or dependency on the host C++ `int`
type. Requirements such as nonnegativity, vocabulary bounds, or the meaning of `-1` belong to the
specific tensor role.

The canonical identifier is `I32`; “INT32” is explanatory prose, not a second accepted name or a
compatibility alias.

#### Common direct-format rules

For a direct tensor, every logical coordinate owns one independent word of the selected format.
Direct formats are shape-agnostic: rank, dimension validity, coordinate traversal, strides,
padding, and alignment are defined by the container and selected layout, not by the scalar format.
Byte order is likewise a layout property and must never be inferred from host-native representation.

Persistence from the same source type is bitwise identity at the logical-word boundary. A conversion
between different source and target types is not implicit. The checkpoint recipe must define it,
including rounding for FP32-to-BF16 and range/integrality checks for any conversion to I32. A
producer must not silently wrap, truncate, or saturate a value merely because the destination word
has a fixed width.

The direct format does not encode a model role. `BF16_CTRL`, `FP32_CTRL`, and `I32_CTRL` are internal
execution `QType` names, not persistent NInfer format identities, and receive no aliases in the
artifact registry. Control parameters, ordinary weights, norms, indexes, and maps use a direct
format plus a separate model-assignment role.

### 3.2 Grouped signed-integer weight identities

The canonical names are closed identifiers with the following readable components:

```text
Q4G64_F16S
│ │   └── one IEEE-754 binary16 scale per logical group
│ └────── 64 logical weights per full group
└──────── 4-bit signed integer weight codes
```

`Q5G64_F16S` and `Q6G64_F16S` follow the same convention. `W8G32_F16S` retains the established W8
spelling for the signed 8-bit weight path. The different leading letter does not imply activation
quantization or a generic family distinction beyond the exact rules in this document.

These four names are identifiers, not a grammar. A parser must compare a name against this closed
registry; it must not accept an unknown combination by splitting a name into components.
Abbreviations such as `Q4`, `Q5`, `Q6`, `W8G32`, and `INT32` may be used in explanatory prose only.

A container representation must resolve its stored identity to exactly one of these canonical names
without constructing or reinterpreting a format. The container contract owns how that identity is
serialized.

### 3.3 `NVFP4`

`NVFP4` is a block-scaled floating-point weight representation, not a signed-integer
`QuantFormat`. For a logical matrix `[N,K]`, every K-axis group contains 16 E2M1 code words and one
E4M3FN scale word. The representation also contains one FP32 serialized weight divisor `d_w` for
the complete matrix.

An E2M1 word has sign bit 3, exponent bits 2:1, and mantissa bit 0. Positive code words `0..7`
decode to:

```text
0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
```

Bit 3 negates that value. Words `0x0` and `0x8` are distinct positive and negative zero words; all
16 code words are valid and must remain bit-exact.

An E4M3FN word has sign bit 7, exponent `e` in bits 6:3, fraction `m` in bits 2:0, and bias 7:

```text
e == 0, m == 0 : signed zero
e == 0, m != 0 : (-1)^sign * m * 2^-9
1 <= e <= 14   : (-1)^sign * (1 + m/8) * 2^(e-7)
e == 15, m < 7 : (-1)^sign * (1 + m/8) * 2^8
e == 15, m == 7: NaN
```

Stored NVFP4 weight scales admit only sign-zero finite words, including positive zero. Negative
values, negative zero, and both NaN words are invalid. The serialized binary32 word `d_w` must be
finite and strictly positive.

For code `c[n,k]`, scale word `s[n,g]`, and `g=floor(k/16)`, the exact represented weight is:

```text
W[n,k] = decode_e2m1(c[n,k]) * decode_e4m3fn(s[n,g]) / d_w
```

The checkpoint recipe copies all three fields from its selected source without requantizing or
canonicalizing them. Activation calibration is not part of this weight format. In particular, a
site-level input divisor used by an NVFP4 execution path is a separate model-role tensor and cannot
be inferred from `NVFP4`, its block scales, or `d_w`.

### 3.4 `NL4B256_F16S`

`NL4B256_F16S` is a super-block codebook weight representation. It is neither a grouped
signed-integer `QuantFormat` nor a member of the Q4/Q5/Q6 family, and Sections 4 through 7 do not
apply to it. For a logical matrix `[N,K]` with `K` a multiple of 256, every row splits along K into
super-blocks of 256 values. Each super-block splits into eight sub-blocks of 32. The format stores:

- one 4-bit index `c[n,k]` per weight, `0..15`;
- one 6-bit sub-scale word `u[n,s]` per sub-block, `0..63`, whose signed sub-scale is
  `ls = u - 32`, in `[-32, 31]`;
- one binary16 super-scale `d[n,b]` per super-block.

The codebook is fixed and part of the format. It has the values of llama.cpp's
`kvalues_iq4nl`:

```text
index : 0     1     2    3    4    5    6    7    8  9   10  11  12  13  14  15
value : -127  -104  -83  -65  -49  -35  -22  -10  1  13  25  38  53  69  89  113
```

For `b = floor(k/256)` and `s = floor(k/32)`, the exact represented weight is:

```text
W[n,k] = binary32(d[n,b]) * (u[n,s] - 32) * codebook[c[n,k]]
```

Every index and sub-scale word is valid. `d` must be finite; its sign is free and both signed
zeros are valid. The product is exact in binary32: `|ls * codebook| <= 4064` fits in 12 bits, and
a binary16 significand has 11 bits. Bits per weight are `4 + 6/32 + 16/256 = 4.25`, the same as
`Q4G64_F16S`.

The canonical encoder profile `SUPERBLOCK_CODEBOOK_SEARCH_V1`
(`tools/convert/common/quantize.py`) uses the column weights of Section 7.2, computed per expert
row block when the importance is `[B,K]`. It works in two steps, in binary32:

1. For each sub-block, it tries 30 index assignments. The signed extreme value is scaled onto the
   value `-127 + t` or `113 + t` for `t` in `-7..7`, and every value takes its nearest codebook
   entry, a tie taking the lower index. It keeps the assignment whose weighted least-squares scale
   explains the most weighted energy, along with that scale.
2. For each super-block, it tries seven binary16 super-scales: the largest-magnitude sub-scale
   mapped onto `-32` times `0.94, 0.97, 1.0, 1.03`, and onto `+31` times `0.97, 1.0, 1.03`.
   For each one, every sub-block tries its rounded sub-scale and the rounded value plus and minus
   one, clamped to `[-32, 31]`. It re-selects the nearest indices and keeps the choice with the
   smallest weighted squared error. The super-block keeps the super-scale with the smallest total.

The format exists for the routed-expert gate/up of `qwen4-35b-a3b`. The quality evidence and the
choice of allocation are in [the artifact reference](qwen4-35b-a3b-artifact.md), Section 14. Its
consumer is the A16 `SparseMoe` route in `src/ops/sparse_moe`, as routed gate/up only. There,
`NL4B256_F16S` pairs with `Q5G64_F16S` down.

## 4. Grouped signed-integer tensor model

### 4.1 Shape and group axis

For the four grouped signed-integer schemes, let a logical quantized weight tensor have rank
`r >= 1`, a positive `K`, and shape:

```text
[D0, D1, ..., D(r-2), K]
```

For `r = 1`, this notation reduces to `[K]` with no leading coordinate.

The last dimension `K` is always the quantization axis. Every coordinate in the leading dimensions
identifies an independent logical row. For a leading coordinate vector `p` and element index `k`:

```text
group(p, k) = (p, floor(k / G))
```

where `G` is 64 for Q4/Q5/Q6 and 32 for W8. A group never crosses a row boundary or any leading
dimension. For a rank-3 expert bank `[E, N, K]`, for example, each `(expert, row)` pair is quantized
independently; a group cannot cross from one expert to another.

The logical scale tensor therefore has shape:

```text
[D0, D1, ..., D(r-2), ceil_div(K, G)]
```

This definition does not assign meanings such as output channel, expert, adapter, or convolution
axis to the leading dimensions. A checkpoint adapter owns any reshape or transpose needed to place
the intended quantization axis last before encoding. It is an abstract scheme definition. The
currently implemented `row-split-k128-v1` layout and canonical producer accept only positive rank-two
matrices `[N,K]`; supporting a higher-rank physical tensor requires an explicitly registered layout
and implementation, or a model recipe that defines a semantics-preserving rank-two reshape.

### 4.2 Final partial group

`K` need not be divisible by `G` at the scheme level. The final group of each row contains
`K - floor(K / G) * G` logical values when that number is nonzero. Its scale and codes are computed
from those logical values only.

A storage layout may physically extend that group or pad the tensor further, subject to all of the
following:

- padding is not part of the logical tensor shape;
- padding must not change any logical scale or code;
- padding must not change any decoded logical value or observable operator result;
- a reader obtains logical and physical extents from its artifact contract and never guesses them
  from payload length.

The scheme does not choose a padded extent, alignment multiple, whether padding is stored, or the
canonical contents of materialized padding. Each storage layout defines those matters and validates
them at its own boundary. A logical encoder produces no physical padding.

## 5. Grouped signed-integer code domains

All four schemes are zero-point-free, weight-only signed-integer schemes. “Symmetric” in this
document means that reconstruction is `scale * signed_code` with zero point zero. It does not mean
that every legal interval has equal positive and negative magnitude.

### 5.1 Q4, Q5, and Q6

The logical code is a two's-complement signed integer of the stated width:

| Scheme | Width | Sign bit | Legal code interval | `qmax` used by reference encoder |
|---|---:|---:|---:|---:|
| `Q4G64_F16S` | 4 | `0x8` | `[-8, 7]` | 7 |
| `Q5G64_F16S` | 5 | `0x10` | `[-16, 15]` | 15 |
| `Q6G64_F16S` | 6 | `0x20` | `[-32, 31]` | 31 |

Every bit pattern of the stated logical width is valid. Conversion between an unsigned logical word
`u` and signed code `q` is:

```text
q = u                         if u < 2^(b - 1)
q = u - 2^b                   otherwise
```

This is not offset binary, sign-magnitude encoding, a codebook index, or an unsigned GPTQ/AWQ
zero-point convention. A storage layout may split or reorder the bits, but after layout decoding the
logical word and signed value must be exactly those defined here.

### 5.2 W8

`W8G32_F16S` uses an 8-bit two's-complement signed code with the deliberately restricted interval
`[-127, 127]`. The byte pattern `0x80`, which would represent `-128`, is outside the valid artifact
language. The project-owned quantizer must never emit it; decoding semantics are defined only for a
valid code stream.

This restriction is part of the scheme, not an encoder preference. A kernel may use a native
signed-byte load because the registered conversion path establishes the code invariant; that
implementation convenience does not make `-128` legal. The trusted local runtime does not rescan
the complete W8 payload solely to prove an invariant already established by its producer.

## 6. Grouped signed-integer scale and reconstruction semantics

### 6.1 Scale representation

Each logical group has exactly one IEEE-754 binary16 scale. It is a dequantization multiplier, not
an inverse scale. There is no zero point, offset, minimum, secondary scale, block exponent, or
codebook.

A valid scale is either:

- positive zero, binary16 bit pattern `0x0000`; or
- a finite positive binary16 normal or subnormal number.

Negative finite values, negative zero, positive or negative infinity, and every NaN are invalid.
Positive binary16 subnormals are valid; consumers must preserve their defined value. In particular,
the minimum positive binary16 scale is `2^-24`, bit pattern `0x0001`.

If a stored scale is positive zero, every logical code in that group must be zero. The converse is
not required: a valid representation may have a positive scale and all-zero codes. The canonical
reference encoder nevertheless emits the unique `scale = +0, codes = 0` representation for an
all-zero source group.

### 6.2 Abstract reconstruction

Let `q[p, k]` be the signed code and `s[p, g]` the binary16 scale for group `g`. The represented
weight is:

```text
g         = floor(k / G)
s32       = exact_binary16_to_binary32(s[p, g])
w_hat[p,k] = binary32(s32 * binary32(q[p, k]))
```

This binary32 expression is the mathematical conformance oracle. Every legal signed code is exactly
representable in binary32, every binary16 value expands exactly to binary32, and their product is
the scheme's represented value. A kernel need not materialize that product or use binary32 at every
stage; its operator-level result is qualified against this oracle with the Op's named criterion for
that implementation profile.

The formula `code / scale` is wrong: the stored scale is a multiplier. An independent scheme decoder
or exact oracle that introduces a zero point, recenters the code interval, or converts the scale
through BF16 implements a different numerical contract. A production kernel may use lower-precision
internal staging, different accumulator precision, or another reduction association; these are
implementation choices, and the observable operator result must pass the Op's named criterion
against the same oracle.

### 6.3 Logical storage cost

For code width `b`, group size `G`, and one 16-bit scale per group, the ideal logical cost for full
groups is:

```text
logical_bits_per_weight = b + 16 / G
```

This produces the values in Section 1. It excludes partial-group overhead, tensor metadata, physical
padding, alignment, indexes, integrity data, and layout-specific duplication. It must not be quoted
as the exact `.ninfer` artifact size.

The apparently finer W8 group is intentional. Q4, Q5, and Q6 retain one shared G64 grouping model
across their existing converter, codec, and kernel paths, while W8G32 is the one current W8
geometry used by the registered Qwen3.8-27B recipe. The assignment of that geometry to model roles
belongs to checkpoint recipes, not to the scheme definition. Its 16-bit scale contributes 0.5 bit
per weight at G32, while the scale contributes 0.25 bit per weight to Q4 at G64; both are 6.25% of
their code payload. This cost calculation explains why the finer W8 grouping is affordable. It is
not independent quality evidence or a claim that G32 is universally optimal.

## 7. Canonical grouped signed-integer encoder

### 7.1 Purpose and input boundary

The canonical profile identity is `WEIGHTED_SCALE_SEARCH_F16_RECIP_RNE_V2`. NInfer owns exactly one
current encoder profile for the four grouped signed-integer schemes. It replaces
`MAXABS_F16_RECIP_RNE_V1`, which always used the maximum absolute value of a group divided by
`qmax`. V1's scale is the first candidate of V2, so V2 never has a larger weighted group error. It
does not encode `NVFP4`.

For each group, the encoder searches a fixed, ordered list of binary16 scales. It keeps the scale
with the smallest importance-weighted squared reconstruction error. Codes are always
round-to-nearest against the stored scale, so the stored scale alone determines them.

The encoder input is a positive rank-two logical matrix `[N,K]` plus an optional column-importance
vector `u[K]`. The checkpoint recipe supplies `u`; for a linear layer it is normally the mean
squared calibration activation of each input column. A recipe that has no calibration data for a
tensor omits `u`, and every column then weighs the same. The current implementation rejects
non-finite source values, non-finite or negative importance, and an unrepresentable
maximum-absolute-value scale. It defines physical tail padding through `row-split-k128-v1`.

Each source value is converted to IEEE-754 binary32 using round-to-nearest, ties-to-even before group
processing. Finite BF16 and binary16 values convert exactly; finite binary32 values are unchanged.
NaN and infinity are never quantized silently. All binary64, binary32 and binary16 operations below
use round-to-nearest, ties-to-even, with no flush-to-zero.

### 7.2 Column weights

```text
d[k] = 1                                  if u is absent or mean(u) == 0
d[k] = u[k] + 0.001 * mean(u)             otherwise          # binary64, logical k only
d[k] = 0                                  for physical padding columns
```

The floor keeps a column that calibration never excited from being ignored completely.

### 7.3 Per-group algorithm

For one logical group of binary32 values `x[i]` with weights `d[i]`, and the scheme interval
`(qmin, qmax)`:

```text
P = max(+0, max_i x[i])                   # binary32 values, -0 normalized to +0
M = max(+0, max_i -x[i])

scale(v):                                 # v is a nonnegative binary64 value
    s = round_f16(round_f32(v))
    if s == +0 and v > 0: s = binary16_from_bits(0x0001)    # 2^-24 underflow rescue
    return s                              # an infinite s is never selected

codes(s)[i]:
    if s == +0: return 0
    inv32 = round_f32(1.0 / s)
    return clamp(round_to_integral_ties_to_even(round_f32(x[i] * inv32)), qmin, qmax)

E(s) = sum_i d[i] * (x[i] - s * codes(s)[i])^2                 # binary64

candidates, in order:
    scale(max(P, M) / qmax)                                     # V1 maximum-absolute-value scale
    base = max(P / qmax, M / -qmin)                             # smallest non-clipping scale
    for f in 0.70, 0.72, ..., 1.10:                             # 21 factors, f = (70 + 2j) / 100
        c = scale(base * f)
        q = codes(c)
        r = sum_i d[i] x[i] q[i] / sum_i d[i] q[i]^2            # weighted least-squares refit,
                                                                # base * f if the denominator is 0
        append c, then scale(max(r, 0))

scale16 = the first candidate with the smallest finite E
code[i] = codes(scale16)[i]
```

If the first candidate overflows binary16, encoding fails. An all-zero group produces only `+0`
candidates and therefore the unique `scale = +0, codes = 0` representation.

`base` anchors on the most negative value as well as the most positive one, so Q4, Q5 and Q6 can
store their minimum codes `-8`, `-16` and `-32`. V1 never used those codes. For W8 the interval is
symmetric, and the clamp still never emits `-128`. The refit and the factors below 1.0 let the
encoder trade clipping of a rare large value for finer resolution of the rest of the group. The
importance weights decide that trade-off by the effect on the layer output instead of on the raw
weight.

The sequence `inv32 = round_f32(1 / scale32)` followed by `normalized32 = round_f32(x * inv32)` is
normative. Replacing it with `round_f32(x / scale32)` can select a different integer code even
though the real-number expressions are algebraically equivalent. The integral rounding examples
are:

```text
+0.5 ->  0       -0.5 ->  0
+1.5 ->  2       -1.5 -> -2
+2.5 ->  2       -2.5 -> -2
```

### 7.4 Conformance

The encoder computes candidate values and sums in binary64, but it does not prescribe a summation
order. A CPU and a GPU implementation can therefore associate `E` and the refit sums differently.
Their selections can differ only when two candidates' errors agree to binary64 rounding, or when a
refit lands within that rounding of a binary16 boundary. A representation conforms to this profile
when, for every group:

1. every code equals `codes(scale16)` exactly;
2. `scale16` is within one binary16 step of a candidate computed by an independent oracle;
3. `E(scale16)` is at most the oracle's minimum candidate error times `1 + 1e-9`.

The checkpoint verifier applies these checks to representative groups with the importance vector
the artifact was converted with.

### 7.5 Alternative encoders

The scheme identity is determined by the persistent representation and reconstruction contract,
not by how a converter found its codes. A documented upstream, calibrated, or error-optimized
encoder may emit the same four schemes if all output codes and scales satisfy Sections 4 through 6.

Such an encoder is not an implicit NInfer user option and cannot silently replace the canonical
path. Its exact recipe and provenance belong to the selected checkpoint's quantization policy. If it
needs a zero point, different group geometry, different scale type, codebook, shared exponent, or
different reconstruction equation, it is a different scheme and must pass the admission process in
Section 11.

Any change to the canonical algorithm that can alter a code or scale creates a new encoder-profile
version and a new recipe identity for every checkpoint that uses it. It does not change the
quantization scheme when the resulting representation still obeys Sections 4 through 6. NInfer
exposes only the one profile selected by each current checkpoint recipe; profile versioning is
provenance, not a user-facing quality menu.

## 8. Conformance responsibilities

### 8.1 Producer and encoder

A conforming producer must:

- emit only a registered numeric format;
- preserve each direct logical word exactly when no source-type conversion is requested;
- apply only a source-type conversion explicitly defined by the checkpoint recipe;
- for a quantized format, preserve the logical shape and last-axis group rule;
- for a grouped signed-integer format, emit one valid binary16 scale per logical group and only
  legal signed codes, including never emitting W8 `-128`;
- for `NVFP4`, emit only valid E2M1 code words, nonnegative finite E4M3FN scale words, and one finite
  positive FP32 weight divisor under Section 3.3;
- record enough checkpoint-recipe provenance for the artifact producer to identify how the values
  were derived;
- when an encoder converts floating-point source values, fail rather than silently quantize
  non-finite source data or emit an unrepresentable scale.

Direct BF16 and FP32 formats can represent non-finite words, so their presence is not a producer
error by itself. Whether such a word is allowed in one tensor is a checkpoint-recipe constraint.
Physical padding is produced and validated by the selected storage layout, not by the logical direct
or quantization encoder.

A grouped signed-integer producer claiming the Section 7 profile must satisfy its conformance
criteria in Section 7.4. Another approved checkpoint recipe may choose different valid words for any
quantization scheme, but it cannot change their registered meaning.

### 8.2 Container and layout

The `.ninfer` container and each registered storage layout must:

- identify the numeric format unambiguously;
- preserve logical shape separately from any physical padded extent;
- reconstruct every direct logical word exactly;
- for grouped signed-integer formats, make the number and ownership of logical groups unambiguous
  and reconstruct every signed code and binary16 scale without inference from a kernel
  implementation;
- for `NVFP4`, reconstruct every E2M1 code word, natural E4M3FN scale word, and the matrix FP32
  divisor under Section 3.3;
- define its canonical physical-padding contents and producer responsibilities, if it materializes
  padding;
- reject unknown formats and unsupported format/layout combinations;
- define the structural checks needed to locate and decode the payload.

The container must not embed an open-ended `(bits, group_size, scale_dtype)` constructor that makes
unregistered combinations valid. Its representation resolves to one closed canonical identity;
that representation belongs to the container contract.

### 8.3 Verifier, loader, and binder

Project-owned producers establish the applicable value invariants while writing the artifact:
direct-word preservation under Section 3.1, legal grouped signed-integer identities, codes, and
scales under Section 3.2 and Sections 4 through 7, and legal `NVFP4` words and divisor under
Section 3.3. Section 7 governs only a producer claiming the canonical grouped signed-integer encoder
profile. The layout codec
preserves those already selected words and owns canonical physical padding. The offline checkpoint
verifier checks the complete target inventory and representative source-to-artifact values.

The runtime reader establishes numeric-format identity, layout compatibility, logical and physical
extents, encoded size, alignment, and payload bounds. The model binder then establishes the exact
format/layout/consumer/shape/compute-profile/GPU whitelist and any cheap role-specific invariant it
needs directly. The generic parser does not own that target support matrix.

The runtime intentionally does not scan every code, scale, direct word, or padding byte of a locally
generated artifact before upload. Consumers may rely on the registered producer's value contract;
codec and operator tests independently protect the representation and numerical interpretation.

### 8.4 Kernel and operator

A consuming kernel or model component must interpret direct logical words according to Section 3.1,
grouped signed-integer identities, codes, and scales according to Section 3.2 and Sections 5 and 6,
and `NVFP4` words and divisor according to Section 3.3. It may choose its private fusion, reduction,
staging, and intermediate precision; the observable Op result is qualified against the independent
oracle with the Op's named criterion for that implementation profile. Kernel implementation details
do not alter the persistent format and must not be needed to decode an artifact independently.

There is no mandatory generic unpack-to-dense fallback. If NInfer has not implemented the exact
combination required by a selected target, conversion or loading fails explicitly rather than
changing formats or selecting a slower compatibility path. Whether a container/runtime permits
load-time persistent repacking is outside this numeric-format contract and cannot change the numeric
meanings defined here.

## 9. Checkpoint and model boundary

This registry does not assign formats to checkpoints. A checkpoint numeric-format
document must separately define, for every persisted source tensor or derived tensor:

- its source checkpoint identity and source tensor or derivation;
- its logical shape and axis interpretation;
- its selected registered direct format or quantization scheme;
- any source-type conversion and, for quantization, its encoder-profile provenance;
- any fusion, concatenation, permutation, flattening, or transpose performed before encoding;
- the cited upstream/public evidence and engineering rationale used to select the complete lossy
  checkpoint recipe.

Those facts may differ between exact checkpoints in the same family. Dense attention, MoE experts,
MTP predictors, vision towers, embeddings, and output heads receive no automatic assignment from
their role names. Section 4 defines how a higher-rank grouped signed-integer expert bank would be
grouped numerically, but the current row-split storage implementation remains rank two; a future MoE
recipe must explicitly register its physical layout or define the reshape used by its compiled
target.

Similarly, a format's presence in a `.ninfer` artifact does not prove runtime support. The selected
model implementation must bind that tensor to a supported model consumer or operator path on the
current execution platform.

## 10. Explicit exclusions

The registry contains no implicit or reserved support for:

- other direct scalar types, including `FP16`, `FP64`, signed widths other than `I32`, and unsigned
  integers;
- other integer widths, including Q2 and Q3;
- alternate group sizes for the four accepted code widths;
- affine quantization other than `Q4G256_F16SO` and `Q4G32_F16SM`;
- per-channel schemes disguised as an arbitrary group size;
- codebook formats other than `NL4B256_F16S`, such as NF4;
- GGUF K-quant, I-quant, or block layouts as scheme aliases; `NL4B256_F16S` represents the same
  values as GGUF `IQ4_XS` but registers only its own contract in Section 3.4 and its own layout;
- GPTQ or AWQ serialization dialects as scheme aliases;
- any other persistent FP8, FP4, microscaling, or shared-exponent format; `NVFP4` registers only
  the exact E2M1/E4M3FN/divisor contract in Section 3.3;
- activation, KV-cache, or recurrent-state quantization.

These are exclusions, not judgments that the methods are poor. They have materially different
numeric or storage contracts, or no demonstrated need in a selected NInfer target. Their existence
in llama.cpp, TensorRT-LLM, vLLM, a model release, or a hardware library is research evidence only;
it does not create a NInfer registry entry, loader branch, conversion option, or kernel obligation.

Binary16 remains the scale component denoted by `F16S`; that use does not imply a direct `FP16`
format. The internal execution names `BF16_CTRL`, `FP32_CTRL`, and `I32_CTRL` are not persistent
registry identities.

## 11. Admission and retirement

### 11.1 Admission trigger

A new numeric format is considered only when an accepted, measurable requirement of a real selected
checkpoint target cannot be met by the current registry and the candidate has a concrete benefit.
Cartesian completeness, upstream popularity, theoretical elegance, or a desire to reserve future
IDs is insufficient.

The proposal must provide:

- the exact checkpoint tensors that need the format;
- the exact logical-word or code/scale representation and reconstruction oracle;
- any required source conversion or a defined quantization encoder;
- for a lossy format, cited credible upstream/public evidence or implementation precedent supporting
  acceptable quality for that checkpoint;
- the intended persistent layout and validation strategy;
- useful operator and kernel paths for the current execution platform;
- measured local value in model residency, verified context, decode, or prefill, together with the
  cited upstream basis for acceptable quality;
- an explanation of why an existing format cannot provide that value and, if the proposal is
  additive, the unique active tensor role that prevents replacement of an existing format;
- the ongoing converter, verifier, loader, kernel, and documentation cost.

NInfer relies on credible publisher, upstream, or public quality evaluation to select a lossy
candidate; independent model-quality qualification is not a local admission deliverable. NInfer
must still verify the exact artifact's structural correctness, codec reconstruction, operator
numerics, runtime behavior, memory use, and end-to-end performance on its own target.

### 11.2 Review outcome

Admission is an explicit project decision. If accepted, the format receives a new canonical name
whose semantics are fully defined before container and consumer support are merged. No existing name
may be silently reinterpreted.

NInfer prefers replacement to permanent accumulation. A format is retired when a new format
supersedes it for all selected targets, when no active checkpoint recipe uses it, when its sole
target is removed, or when its maintenance cost is no longer justified by an active role. The old
converter, loader, dispatch, kernels, and active requirements are removed together after affected
artifacts are regenerated. The project does not keep aliases, fallback readers, deprecated options,
or compatibility shims solely to preserve a project-owned historical format.

Removing implementation support does not permit old artifacts to be decoded under a different
meaning. A retired canonical name is not reused or reinterpreted for another meaning. Historical
evidence may retain the old definition, while the current registry lists only what the current
NInfer product owns.

## 12. Required conformance evidence

Implementation of this document is protected at the representation boundary, not by tests that scan
enum spellings or private kernel layout. The retained codec and encoder evidence covers:

- exact representative BF16, FP32, and I32 word round trips, including signed zeros, subnormals, NaN
  payload bits, and integer extrema, plus rejection of implicit cross-type encoding;
- Q4, Q5, Q6, and W8 plane bit order, legal interval endpoints, encoded-size geometry, partial-K zero
  padding, consecutive row views, and arbitrary row gathers;
- `NL4B256_F16S` encode/decode round trips of every index, sub-scale word, and signed binary16
  super-scale, exact binary32 reconstruction, encoded-size geometry, and the encoder's weighted
  error against a nearest-index reference;
- all 16 E2M1 words, all 256 E4M3FN words, NVFP4 scale/divisor validity, the exact divisor-based
  reconstruction equation, and known block-scale swizzle offsets;
- canonical binary16 scale rounding, reciprocal-multiply rather than direct division, positive and
  negative ties-to-even, minimum-subnormal rescue, and rejection of non-finite or overflowing source
  groups and of invalid importance;
- minimum codes reached through the negative anchor, a weighted group error never above the
  maximum-absolute-value scale's, and identical CPU and GPU words on random data;
- canonical quantization followed by exact stored code/scale decode for a partially populated group.

For direct formats, the independent decode oracle is the abstract logical word in Section 3.1. For
grouped signed-integer formats, it is the binary32 reconstruction in Section 6.2. Their encode
oracle is an independent host implementation of the candidate list in Section 7, and production
converters claiming that profile are checked against it with the Section 7.4 criteria rather than
defining the oracle through their own arithmetic. The `NVFP4` decode oracle is the E2M1/E4M3FN/FP32 divisor
reconstruction in Section 3.3; its current producer is protected by exact source-word comparison
rather than Section 7. An NVFP4 Op oracle starts from the represented public activation and this
exact-decoded persistent weight. A site-level activation divisor and any private activation
quantization do not alter the ideal Op formula; their numerical effects are covered by the
production route's output criterion rather than reproduced inside the oracle. Numerical operator
tests separately protect the combinations used by the registered target, including their public
input/output formats, output tolerance, and real target shapes. Private activation quantization,
staging, and accumulation remain implementation choices.

## 13. Integration summary

This decision leaves directory, metadata encoding, integrity, sharding, and physical-layout choices
to the container and layout contracts. This numeric-format decision does not leave the following
questions open:

- persistent low-bit weights use the four grouped signed-integer identities, the two affine
  identities, `NL4B256_F16S`, `NVFP4`, or named expert planes bound by the Inkling contract;
- direct persistent tensors use only `BF16`, `FP32`, and `I32`, with the exact logical words in
  Section 3.1;
- quantization groups run along the final logical dimension and never cross a leading coordinate;
- the four grouped signed-integer formats use one finite nonnegative binary16 multiplier per group,
  with codes and reconstruction defined in Sections 5 and 6;
- `NL4B256_F16S` uses 4-bit indices into the fixed `kvalues_iq4nl` codebook, one signed 6-bit
  sub-scale per 32 values and one finite binary16 super-scale per 256 values under Section 3.4,
  encoded by `SUPERBLOCK_CODEBOOK_SEARCH_V1`;
- `NVFP4` uses E2M1 codes, one E4M3FN scale per K-axis group of 16, and one positive FP32 matrix
  divisor under Section 3.3;
- the canonical `WEIGHTED_SCALE_SEARCH_F16_RECIP_RNE_V2` encoder applies only to the four grouped
  signed-integer formats; it selects an FP16 scale by importance-weighted error and chooses codes by
  binary32 reciprocal-multiply against that scale;
- the container, checkpoint recipe, compute profile, and runtime-state codecs remain separate
  contracts.

The `.ninfer` container specification references these definitions rather than restating or
specializing them for one model. A model-specific numeric recipe may select and combine the formats,
but it cannot redefine them. This is the boundary that allows NInfer to add deeply optimized
checkpoints without turning the core tensor representation into either a Qwen3.8-27B artifact or an
unbounded compatibility framework.
